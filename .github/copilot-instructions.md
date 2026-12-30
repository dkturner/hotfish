<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

<!-- GitHub Copilot instructions for the hotfish codebase -->
# Hotfish: quick AI coding guidance

This file contains focused, actionable guidance for an AI coding assistant working in the hotfish repository.

Key facts (big picture)
- hotfish is a small C++ library that provides a higher-level interface over Vulkan. The library builds as a shared library `hotfish` and also exposes Python bindings via pybind11 (see `python/python.cc`).
- Main components: `hotfish/` (library sources), `samples/` (demo apps), `extern/` (third-party deps bundled), and top-level CMake for build orchestration (`CMakeLists.txt`).
- Render flow: Window -> ResourceGroup -> Pipelines/DescriptorSets -> DrawContext -> present. See `python/python.cc` for the mapped API and `hotfish/drawcontext.cc` / `hotfish/window.cc` for implementation details.

Developer workflows
- Build: project uses CMake. Typical out-of-tree build:
  - mkdir build && cd build
  - cmake -S .. -B .  (ensure Vulkan, Python dev headers if you want Python bindings)
  - cmake --build .
  Binary artifacts and embedded shader SPIR-V are placed into `build/hotfish`.
- Shaders: GLSL shaders in `hotfish/*.vert|*.frag` are compiled to SPV by the CMake custom target `spv_shaders`. Modify shaders then build to regenerate .spv files.
- Python bindings: enabled when CMake finds Python dev and pybind11 (see `CMakeLists.txt`). The `pybind11` submodule is used from `extern/pybind11` when available.
- Samples: `samples/*` contain example `main()`s that link the shared `hotfish` library. Run samples from `build/samples` after building.

Project-specific conventions and patterns
- FileEmbed: The build embeds compiled SPIR-V and resources into C sources via `FileEmbed.cmake` (see `cmake/FileEmbed.cmake` and `buildfile_embed/`). When editing shader files, expect them to be recompiled and re-embedded by the build.
- Python integration: high-level API exposed under `hotfish.pyscene` (declarative scene graph) and `hotfish.direct` (low-level wrappers). See `python/python.cc` for exact function/class names used by samples.
- Resource lifetime: `ResourceGroup` objects own GPU resources in a hierarchical way; deleting a ResourceGroup frees its children. Look at the `ResourceGroup` methods used in bindings (e.g., `allocateBuffer`, `addPipeline`) for usage examples.
- Mesh editing: geometry helpers like `SurfaceMesh::beginEdit()` are used by samples (e.g., `samples/cloth.cc`) to create and mutate geometry before triangulation.

Integration points and external dependencies
- Vulkan is required at build time and runtime. CMake finds Vulkan via `find_package(Vulkan REQUIRED)`.
- Optional CUDA: Linux builds enable interop when CMake finds the CUDA toolkit and static runtime. The `cuda_interop` sample also needs a CUDA compiler.
- Third-party libraries: GLFW (windowing), glm (math), VulkanMemoryAllocator, pybind11, stb. These are in `extern/` and wired in CMake.

Where to look for examples and quick edits
- Follow the C++-first API policy in README.md. Implement shared features in the public SDK under `include/hotfish/` and `hotfish/`, add native tests, then expose them in `python/` and test Python parity. Keep language and framework adapters thin. Bindings must use `hotfish::linalg` and have no GLM dependency.
- To add a new sample: add a file in `samples/`, add it to `samples/CMakeLists.txt`, and link against the `hotfish` shared library. See `samples/cloth.cc` for a full example.
- To add a shader: add a `.vert`/`.frag` file into `hotfish/`; the top-level `hotfish/CMakeLists.txt` already scans and adds compilation commands.

Common pitfalls for automation
- The build embeds generated SPIR-V into C source; changes to shaders require a full CMake build so the custom commands run and `file_embed` gets updated.
- Python bindings are only built if development headers and the Python interpreter are found by CMake. If tests or samples expect `hotfish` Python module, ensure `Python` is discoverable to CMake.

Quick code snippets (copyable references)
- Create a window in C++: Window::create(validationEnabled, "title", width, height) (see `samples/cloth.cc`).
- Use DrawScope in Python/C++: with DrawScope(window) as dc: ... (bindings in `python/python.cc` map __enter__/__exit__ behavior).

If anything here is unclear or you need more specific guidance (test commands, CI hooks, or architecture diagrams), tell me what area to expand and I will iterate.
