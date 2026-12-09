<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

# Hotfish features

## Implemented

### Vulkan rendering and device control

- **Windowed and headless operation.** Create a window and its Vulkan device in one call, or create a compute-only or graphics-capable device without a display. Graphics devices can own resource groups and draw to images. Select an adapter by UUID and query its CUDA sharing capability. [Device API](include/hotfish/hotfish.hpp) · [GPU selection](README.md#gpu-selection)
- **GPU resources.** Allocate device-local and host-visible buffers, describe buffer regions, and upload textures from files or streams. Set uniform and storage bindings and use timeline semaphores for explicit waits and signals. [Resource API](include/hotfish/hotfish.hpp)
- **Render passes and pipelines.** Record indexed, non-indexed, and instanced draws. Configure vertex layouts, primitive topology, depth testing, culling, blending, multisampling, descriptors, push constants, and subpass attachments. A frame scope submits recorded work and presents window frames. In-flight frames retain the resources they use. [Direct API](include/hotfish/hotfish.hpp)
- **Custom shaders.** Use GLSL or SPIR-V for vertex, fragment, and compute shaders. Record compute dispatches between render passes or submit them directly on the device. Build material techniques with shader graphs in C++ or Python. [Custom shader example](samples/custom_shader.cc) · [C++ shader graph API](include/hotfish/shadergraph.hpp) · [Python shader graphs](doc/python/pyscene.rst#shader-graphs)
- **Render to textures.** Draw to 2D images or individual cubemap faces and sample the result in later passes. Hotfish manages the associated image layout transitions. Image-backed passes use one sample and one mip level. [Render targets](README.md#rendering-to-textures) · [Cubemap example](samples/cubemap_mirror.cc)
- **Render to tensors.** Copy a rendered `RGBA_FLOAT32` 2D image on the GPU into a packed `float32` tensor shaped `(height, width, 4)`. A Vulkan program can consume the tensor in the same frame. A CUDA consumer can share the tensor buffer after submission. Host readback is available through a host-visible tensor. [Render-to-tensor guide](README.md#render-to-a-tensor)
- **Window input.** Poll pointer position, buttons, scroll, editing keys, committed text, and keyboard modifiers. Use cursor modes, clipboard access, and raw mouse motion where the platform supports it. [Window API](include/hotfish/hotfish.hpp)

### 3D scenes, meshes, and rigs

- **Scene and render graphs.** Compose transforms, materials, textures, and meshes into named scene nodes. Build independent drawables and set camera and projection transforms. Orbit controls, screen projection, and ray construction support interactive views. [Scene API](include/hotfish/scenegraph.hpp) · [Independent drawables example](doc/tutorial/examples/scene_independent.py)
- **Model import and procedural geometry.** Load Wavefront OBJ, glTF/GLB, and supported Blender `.blend` assets, including Zstandard-compressed saves and Blender 5.x meshes with packed or external image textures. Build indexed meshes in application code and inspect vertex and index streams. C++ geometry utilities include polygon triangulation, bounding boxes, BVHs, and ray intersections. [Python scene bindings](python/pyscene.cc) · [Geometry API](include/hotfish/geometry.hpp)
- **Lighting and materials.** Place directional, point, and spot lights in a scene and edit their properties between frames in C++ or Python. Built-in techniques include metallic-roughness PBR with base-color and material textures, a procedural sky and horizon, and wireframe with a solid fallback on devices without fragment barycentrics. [Scene lights](doc/python/pyscene.rst#scene-lights) · [Built-in techniques](hotfish/techniques.cc)
- **GPU skinning and mesh updates.** Import glTF skin data and Blender armatures and weights. Edit local joint poses by name or record a packed pose tensor directly. Stream per-frame vertex attributes from the host or bind packed tensor views as vertex attributes. Skinning exposes frame-local joint transforms and deformed vertices to other GPU work. [Mesh tensor bindings](README.md#drive-mesh-attributes-from-tensors) · [Rig inputs and outputs](README.md#drive-a-scenegraph-rig)

### Canvas UI and plots

- **Declarative and programmatic UI.** Define a tree in Canvas XML or build it from C++ or Python. Draw rectangles, text, inputs, polylines, and plots into a GPU-composited layer. Bind content, coordinates, visibility, and point lists to application data. [Canvas API](include/hotfish/canvas.hpp) · [Panel example](doc/tutorial/examples/canvas_panel.py)
- **Canvas styling and fonts.** Use tag and class rules, interaction states, CSS constants, gradients, borders, shadows, and visibility transitions. Use the bundled Open Sans font or register custom MSDF atlas families with per-glyph fallback. [Canvas CSS](doc/canvas-css.md) · [Fonts](README.md#canvas-fonts)
- **Interactive controls.** Bind named click handlers and edit bound single-line text fields with keyboard focus, selection, and clipboard support. [Canvas text input](README.md#canvas-text-input)
- **Live charts.** Bind a `<plot>` to data records and layer line, area, and scatter marks. Plots provide automatically scaled linear axes, grid lines, ticks, axis titles, and scatter hover labels. [Canvas plots](README.md#canvas-plots)

### Tensor compute and interop

- **Tensor storage and views.** `Tensor` owns packed storage and `TensorView` describes typed, strided regions of Direct buffers. The tensor API supports `float32` and `uint32` storage and up to eight axes. Programs accept strided inputs and packed outputs. [Tensor API](include/hotfish/tensor.hpp)
- **Declarative GPU computation.** Compile reusable shape-specialized programs from symbolic inputs and scalar parameters. Operations include broadcast arithmetic, maximum, fixed-axis selection, axis insertion, sum, norm, indexed gather, and scatter-sum. The compiler fuses compatible expressions and exposes generated GLSL. C++ includes a CPU reference evaluator. [Tensor compute](README.md#tensor-compute) · [Program tests](tests/tensor_program_tests.cc)
- **Automatic differentiation.** Compile symbolic gradients and vector–Jacobian products to Vulkan, and call compiled computations from PyTorch autograd or TensorFlow `GradientTape`. Deformable models expose differentiable membrane and solid strain energy. [Tensor API](doc/python/tensor.rst#automatic-differentiation) · [Elastic energy](doc/python/physics.rst#differentiate-elastic-energy)
- **Checkpointed rollouts.** Run batched tensor steps over a sequence of actuator commands and differentiate final state and observations. A CUDA-shared bridge keeps framework inputs, outputs, and gradients on a compatible NVIDIA GPU. [Rollout API](doc/python/tensor.rst#checkpointed-rollouts) · [Walker sample](samples/differentiable_walker.py)
- **Ordered and asynchronous execution.** Run a program or repeat a bound sequence over persistent buffers. Record it in a render frame, or submit it asynchronously and poll or wait on its completion handle. Programs and custom dispatches share the same device execution infrastructure. [Tensor compute](README.md#tensor-compute)
- **Automatic compute and render synchronization.** Hotfish tracks declared buffer ranges on a single device queue. Compiled programs declare their own accesses, custom compute uses `ComputeBinding`, and drawing declares reads through buffer bindings. A dependency is inserted for overlapping accesses involving a write. Host access and CUDA handoffs have separate synchronization. [Async binding tests](tests/python_bindings.py) · [Access tracking](hotfish/buffer_access.cc)
- **Zero-copy PyTorch and DLPack sharing.** Share Hotfish-owned host-coherent storage with CPU consumers or use `cuda_shared=True` for GPU storage shared with PyTorch on a compatible NVIDIA GPU. Vulkan and CUDA must select the same GPU. The Linux CUDA path supports blocking handoffs and stream-scoped semaphore handoffs. DLPack export also supports TensorFlow consumers through its capsule API. [Interop guide](README.md#share-storage-with-pytorch-and-tensorflow) · [Framework tests](tests/tensor_interop.py)

### Physics

- **Coupled physics.** One Vulkan world simulates rigid bodies, triangle shells, and tetrahedral solids. Rigid bodies exchange forces and torques with deformable meshes through analytic and signed-distance-field colliders. The solver targets small scenes run in independent batches. [C++ API](include/hotfish/physics.hpp) · [Python API](doc/python/physics.rst) · [Coupling sample](samples/physics_coupling.py)
- **Collision acceleration.** The forward solver refits GPU hierarchies for rigid bodies and deformable surface faces. Each solver block uses its own contact list, and compact contact buffers grow and retry blocking steps when a dense scene needs more capacity. [Contact storage and overflow](doc/python/physics.rst#contact-storage-and-overflow)
- **Articulated 3D bodies and feedback.** Fixed joints, driven hinges and sliders, and compliant limits work in the coupled world. GPU motor tensors drive full batches and the solver exposes joint readings and contact forces as tensors. PyTorch and TensorFlow controllers can keep data on CUDA. [Batched motor feedback](doc/python/physics.rst#batched-motor-feedback)
- **Differentiable rigid and coupled rollouts.** Differentiate motor commands, friction, and elastic stiffness through rigid–rigid and rigid–deformable contact with analytic and SDF colliders. The semi-implicit rollout supports PyTorch and TensorFlow. [Differentiable coupling](doc/python/physics.rst#differentiable-coupling) · [Driven wheel](samples/articulated_wheel.py)
- **Differentiable planar mechanisms.** Batched point masses, spring links, driven hinges, and frictional ground contact compile to differentiable tensor steps. A PyTorch walker sample learns from the motion produced by its motor commands. [Physics API](doc/python/physics.rst#differentiable-planar-mechanisms) · [Walker sample](samples/differentiable_walker.py)

### APIs, samples, and release checks

- **C++ and Python APIs.** The C++20 SDK exports a CMake target. The Python API uses snake case across `direct`, `pyscene`, `canvas`, `tensor`, `physics`, and `linalg`. Math helpers cover vectors, matrices, camera transforms, and quaternions. C++ also provides worker pools and producer–consumer queues. [SDK setup](README.md#c-sdk) · [Python reference](doc/python/index.rst) · [Threading API](include/hotfish/threading.hpp)
- **Examples and tutorials.** The examples include triangle and teapot rendering, scene composition, Canvas panels, cubemap reflection, and tensor-driven geometry. [Examples](README.md#documentation-and-examples)
- **Live neural field.** The sample trains a PyTorch model for a 3D scalar function, shares slice predictions and residuals with Vulkan on the GPU, and provides live training controls and loss curves across runs. [Neural field](samples/neural_field/README.md)
- **Build and release verification.** Linux CI runs Vulkan validation on source builds, a standalone C++ SDK consumer, and repaired x86-64 CPython 3.11 and 3.12 wheels built with CUDA interop. Separate hardware checks exercise the PyTorch-to-Vulkan-to-PyTorch render path and the neural field on NVIDIA. Windows x64 source and wheel build instructions use MSYS2 UCRT64. [Distribution workflow](.github/workflows/distribution.yml) · [Release checks](README.md#release-checks) · [Windows builds](README.md#windows-x64)

## In progress

- **Hardware verification.** The Radeon source build passed headless compute and graphics checks with CUDA compiled in. Remaining Radeon coverage includes the installed wheel and windowed presentation on a DRI3-capable X11 session. [Radeon setup](README.md#radeon-hardware-checks)
- **Advanced SceneGraph lighting and materials.** Further work includes light import, transparency ordering, shadows, and broader tangent-space material support. [Render graph builder](hotfish/rendergraph_build.cc) · [Built-in techniques](hotfish/techniques.cc)

## Experimental

- **Cloth and rigid-body demonstrations.** Samples compose declarative tensor programs, custom compute, and GPU-backed drawables. Cloth uses a mass–spring sheet and signed-distance-field contact against a skinned character or sphere. The rigid-body example demonstrates integration and rendering of state held in GPU buffers. [Cloth tutorial](doc/tutorial/index.html#cloth) · [Rigid-body sample](samples/rigidbody.cc)
- **Learning to walk.** The sample trains and replays a planar walking policy while rendering a skinned character and a live HUD. PyTorch trains the policy and MuJoCo supplies CPU contact dynamics. [Walking sample](samples/learn_to_walk/README.md)

## To do

- **Broader tensor sharing.** Support importing compatible external allocations, including eligible existing PyTorch tensors. [Interop design](devnotes/tensor-architecture.md#9-pytorch-interoperability)
- **Richer tensor programs.** Add general contractions, specialized sparse and segmented reductions, more compiler optimizations, and conditional or convergence-driven execution. Explore efficient Hessian evaluation for local energy and constraint expressions. [Tensor architecture](devnotes/tensor-architecture.md)
- **Renderer and asset coverage.** Complete tessellation pipeline binding, mipmap generation, and broader Vulkan configuration. Expand scene animation and glTF import to cover animation clips, morph targets, cameras, and sparse accessors. Finish asynchronous attribute updates and loading compiled render graphs from streams. [Project TODO](TODO) · [glTF importer](hotfish/parse_gltf.cc)
- **Broader physics coverage.** Deformable self-contact, continuous collision detection, and parallel solving within each environment remain future work. [Declarative physics design](devnotes/tensor-architecture.md#8-foundation-for-declarative-physics)
- **Robotics support after 1.2.** Add robot model import, robotics-oriented joint drives, and sensor APIs.
