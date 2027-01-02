<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

# hotfish

Hotfish is an open-source C++20 and Python framework for real-time 3D graphics, differentiable physics and GPU tensor computation. Built on Vulkan, it brings simulation, rendering and machine learning together in a shared GPU execution environment. Define physical systems, differentiate their behaviour, train neural networks and visualise the results interactively. Hotfish supports headless and interactive applications, with native PyTorch and TensorFlow interoperability and zero-copy GPU memory sharing on compatible NVIDIA hardware.

Feedback, suggestions, and feature requests are most welcome! Raise an issue on the [github page](https://github.com/dkturner/hotfish), or [email the developer](mailto:hotfish.obscure734@slmail.me).


## Quickstart

### Python

Install Hotfish in your Python environment:

```sh
python -m pip install hotfish
```

If pip has no matching distribution, install a matching Hotfish wheel from the GitHub Actions artifacts with `python -m pip install` followed by the wheel file. Independent GitHub Actions workflows build wheels for CPython 3.10 through 3.15 on manylinux x86-64, Windows x64, and macOS 26 or newer on Apple Silicon.

On GNOME Wayland, install the GTK plugin for libdecor to use the desktop theme for window borders and title bars. On Ubuntu, run `sudo apt install libdecor-0-plugin-1-gtk` and relaunch the application. This applies to Python and C++ applications. Fullscreen windows have no frame.

Browse the [Python sample gallery](https://dkturner.github.io/hotfish/#samples) for screenshots and ready-to-run ZIPs. Extract the [tutorial samples](https://dkturner.github.io/hotfish/tutorial/hotfish-tutorial.zip) and run `python teapot.py` from that folder. In a source checkout, run the equivalent command from the repository root.

```sh
python doc/tutorial/examples/teapot.py
```

### Building the Python bindings


First read the section below on building the C++ source, as there are a few steps required to set up your build environment. Once hotfish is building, use the following commands to build the Python bindings. Note that this will build a Python module specific to the environment you were in when you built it, and it won't be reusable with different Python versions.

```sh
cmake -S . -B build -DHOTFISH_BUILD_PYTHON=ON \
  -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build --target _hotfish
# test the build
PYTHONPATH=build/python python doc/tutorial/examples/teapot.py
```

## Documentation and examples

- [Feature status](FEATURES.md) lists implemented capabilities, experimental samples, and work still open.
- [Roadmap](ROADMAP) outlines the proposed features, demonstrations and release checks for 1.5, 1.6 and 2.0.
- [Python tutorial](https://dkturner.github.io/hotfish/tutorial/) starts with a rotating teapot, then introduces a Canvas interface, scene graphs, GPU calculations, and optional PyTorch integration. Run `python -m http.server 8000 --directory doc` from the checkout to preview live code snippets at `http://localhost:8000/tutorial/`.
- [Advanced cloth tutorial](https://dkturner.github.io/hotfish/tutorial/#cloth) builds a mass–spring sheet, adds GPU collision, and reproduces the walking Blender character from the C++ sample. The download includes `cloth.py` and the Offset Geometric Contact example. Run `python cloth_ogc.py --stage fold` to see cloth self-contact with a procedural scene. [Cloth downloads](https://dkturner.github.io/hotfish/tutorial/hotfish-cloth.zip)
- [Python testing showcase](https://dkturner.github.io/hotfish/tutorial/hotfish-showcase.zip) exercises the rendering, Canvas, scene, linear algebra, and tensor bindings together. Run `python showcase.py --frames 120` for a repeatable windowed check or `python showcase.py --headless` for the numerical checks. Add `--interop torch` or `--interop tensorflow` to check DLPack sharing.
- [Jelly cube](https://dkturner.github.io/hotfish/#jelly-cube) tosses a spinning soft solid into a glass box. Run `python jelly_cube.py` from the extracted ZIP. Press Space to pause and R to replay the toss.
- [Background loading](https://dkturner.github.io/hotfish/#background-loading) streams textured models while rendering. Run `python background_loading.py --headless --workers 4 --loads 24` to measure frame times and staging memory. Both samples require Hotfish 1.4.1 or later.
- [Neural field showcase](samples/neural_field/README.md) trains a 3D scalar field live with CUDA PyTorch and displays its predictions and errors from shared GPU tensors. Adjust training settings and compare loss across runs in Canvas.
- [Canvas CSS reference][canvas-css] lists the available selectors, properties, and transitions.
- The C++ API reference is generated from the public headers. With Doxygen installed and `HOTFISH_BUILD_DOC=ON`, run `cmake --build build --target hotfish-doc` and open `build/doc/html/index.html`. The Python bindings expose docstrings through `help()`.
- [Learning to walk](https://github.com/dkturner/hotfish/blob/main/samples/learn_to_walk/README.md) is an experimental Python sample included in the tutorial ZIP. It visualizes a learned policy while training runs in the background.
- [HDR studio](samples/hdr_environment.py) shows metals and dielectrics at five roughness levels with HDR lighting, MSAA, temporal AA, bloom and lens flare. Run `python samples/hdr_environment.py` or supply a Radiance `.hdr` file.
- [Robot camera](samples/robot_camera.py) simulates a URDF arm and captures batched depth and link masks into a tensor. Run `python samples/robot_camera.py --follow` to steer the arm by waving at your webcam. Use `--preview` to display a new capture or `--view observations.npz` to open a saved one. Webcam modes use OpenCV.

After changing a downloadable sample, run `python doc/package_examples.py` to refresh the ZIP files from the source.

## Building the C++ source

Build with CMake 3.24 or newer, a C++20 compiler, and the Vulkan development tools including `glslc`. Hotfish also uses glslang, SPIRV-Tools, Expat, and nlohmann/json. Install the Wayland and X11 development libraries on Linux. Initialize the pinned submodules with `git submodule update --init --recursive`. See the [Ubuntu package list](#ubuntu-source-builds) for a source build on Ubuntu.

```sh
cmake -S . -B build-sdk -DCMAKE_BUILD_TYPE=Release -DHOTFISH_BUILD_PYTHON=OFF \
  -DHOTFISH_BUILD_SAMPLES=OFF -DHOTFISH_BUILD_DOC=OFF -DBUILD_TESTING=OFF
cmake --build build-sdk
cmake --install build-sdk --prefix "$PWD/install" --component sdk
cpack --config build-sdk/CPackConfig.cmake -G TGZ -B dist
```

Point your project's `CMAKE_PREFIX_PATH` at the install prefix or extracted SDK archive. Link against the exported target.

```cmake
find_package(hotfish CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE hotfish::hotfish)
```

Linux distribution builds include CUDA interop. Linux source builds enable it automatically when the CUDA toolkit and static runtime are available. Set `HOTFISH_ENABLE_CUDA=ON` to require CUDA at build time or `HOTFISH_ENABLE_CUDA=OFF` to disable it. Only the `cuda_interop` sample needs a CUDA compiler.

### Ubuntu source builds

Install the build tools and development packages. The Linux build compiles GLFW with Wayland and X11 support, so these headers are required even for headless tests.

```sh
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake git ninja-build \
  glslc glslang-dev spirv-tools libvulkan-dev libexpat1-dev nlohmann-json3-dev \
  libwayland-dev libxkbcommon-dev libxcb1-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
  libdecor-0-plugin-1-gtk
```

`glslc` compiles the bundled shaders at build time. Hotfish links against glslang to compile shaders at runtime. Ubuntu's `libshaderc-dev` pulls in `glslang-dev` as a dependency. [Ubuntu Shaderc package](https://packages.ubuntu.com/resolute/libshaderc-dev)

For Python bindings built with Ubuntu's `python3`, also install `python3-dev`. Hotfish builds against the pinned `extern/pybind11` submodule.

### macOS on Apple Silicon

Install Xcode and its command-line tools, then install the LunarG Vulkan SDK. Set `VULKAN_SDK` to the `macOS` directory inside that installation. The GitHub Actions job runs on macOS 26 using MoltenVK from SDK 1.4.350.1. [LunarG macOS setup](https://vulkan.lunarg.com/doc/view/1.4.350.0/mac/getting_started.html)

```sh
brew install expat nlohmann-json ninja python@3.12
python3.12 -m venv build/macos-venv
source build/macos-venv/bin/activate
python3 -m pip install 'cmake>=3.28,<4' numpy
export PATH="$VULKAN_SDK/bin:$PATH"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
export VK_ADD_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
cmake -S . -B build/macos -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix expat);$(brew --prefix nlohmann-json)" \
  -DCMAKE_DISABLE_FIND_PACKAGE_Doxygen=ON -DHOTFISH_BUILD_DOC=OFF \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build/macos
python3 tests/release_checks.py ctest build/macos
```

### Windows x64

Use the MSYS2 UCRT64 MinGW toolchain and its Vulkan, glslang, SPIRV-Tools, Expat, and nlohmann/json development packages. Run these PowerShell commands with the UCRT64 `bin` directory on `PATH`.

For Clang, install `mingw-w64-ucrt-x86_64-lld` in the UCRT64 shell so CMake can use LLVM's linker for the static runtime archives.

```powershell
$env:CC = "clang"
$env:CXX = "clang++"
cmake -S . -B build-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release -DHOTFISH_BUILD_PYTHON=OFF -DHOTFISH_BUILD_SAMPLES=OFF -DHOTFISH_BUILD_DOC=OFF -DBUILD_TESTING=OFF
cmake --build build-sdk
cpack --config build-sdk/CPackConfig.cmake -G ZIP -B dist
```

The SDK ZIP includes the MinGW import library and the Hotfish DLL. Hotfish links the GCC runtime, libstdc++, winpthreads, glslang, SPIRV-Tools, and Expat statically. Build consumers with a compatible MinGW toolchain and link their runtime statically too if you want to ship them without GCC runtime DLLs. Add the extracted SDK's `bin` directory to `PATH` when running a consumer, or ship the Hotfish DLL alongside its executable. Install a Vulkan 1.3 driver on the target machine.

For a `win_amd64` wheel, set `$windowsPython` to the full path to a standard Windows x64 CPython executable. The MSYS2 Python interpreter uses a different extension ABI. Keep the UCRT64 compilers and dependencies available for the native build.

```powershell
$env:CC = "clang"
$env:CXX = "clang++"
$env:CMAKE_GENERATOR = "Ninja"
& $windowsPython -m pip install build
& $windowsPython -m build --wheel --outdir dist
```

The UCRT64 wheel includes the Hotfish DLL and Vulkan loader. Running Hotfish requires a Vulkan 1.3 driver.

## Python bindings

### C++-first API policy

Implement shared functionality in the public C++ SDK under `include/hotfish/` and test it from C++ before exposing it to Python. This includes numerical operations, GPU scheduling, differentiation rules, importers and shader construction. Keep Python-specific argument conversion, ownership, operators, context managers and NumPy, PyTorch or TensorFlow integration in the adapters. Bindings use `hotfish::linalg` for math. They must neither include nor link GLM.

| Feature | Public C++ headers |
| --- | --- |
| Camera matrices, quaternions, spline interpolation and weighted pins | `linalg.hpp`, `geometry.hpp`, `physics.hpp` |
| [Tensor material laws and differentiable spline steps](devnotes/fabric-elements.md) | `tensor.hpp`, `physics.hpp` |
| Tetrahedral meshes and embedded surfaces | `physics.hpp` |
| Ordered state updates, reverse mode and checkpointed rollouts | `tensor.hpp`, `rollout.hpp` |
| Vertex blocks, surface contact, projection and rods | `vertex.hpp`, `surface.hpp` |
| Particle queries and rigid coupling | `particles.hpp` |
| URDF assemblies, depth and segmentation cameras | `robot.hpp` |
| Compute, full-screen and material kernels | `shader_kernel.hpp` |

Run `api_tests` for native examples. Compiled sequences retain graph temporaries. Keep externally bound buffers, solver objects and their owning resource groups alive through execution. In Python the bindings retain those dependencies for you.

### Python modules

- `hotfish.direct` exposes windows, render passes, subpasses, pipelines, buffers, and frame recording.
- `hotfish.pyscene` loads and builds scene graphs and compiles them into render graphs.
- `hotfish.geom` edits polygon and triangle meshes, runs solid Booleans, and builds spatial indices.
- `hotfish.canvas` loads XML/CSS or builds a Canvas in Python. Its renderer accepts a live dictionary or `PropertyBag` and uses the built-in Open Sans atlas by default.
- `hotfish.tensor` compiles symbolic expressions into reusable Vulkan compute programs.

Building the `_hotfish` target stages an importable package in the build directory's `python` subdirectory. Source builds require Python 3.10 or newer.

Wheels include generated type stubs for the native bindings and a `py.typed` marker. Select the environment where you installed the wheel in your editor for completion and signature help. To generate the same stubs for a local CMake build, install `pybind11-stubgen==3.1.0` and `typing-extensions>=4.6` in the build interpreter before configuring CMake. Building `_hotfish` generates the stubs from the linked extension in `build/python/hotfish/_hotfish/`.

Build a local wheel with `python -m build --wheel`. Each platform uploads its tested wheels as GitHub Actions artifacts. Linux repairs `manylinux_2_39_x86_64` wheels with auditwheel and also builds the C++ SDK archive. macOS repairs arm64 wheels with delocate and bundles MoltenVK and its driver manifest. Windows runs the headless release checks with Mesa lavapipe. See [Release checks](#release-checks) to launch a build.

On Linux x86-64, run `python build_wheels.py <conda-env>` to build a wheel for a Conda environment and repair it for `manylinux_2_39_x86_64` before saving it to `wheelhouse/`. The script uses `auditwheel` and `patchelf` from `PATH` when available and installs them in a temporary virtual environment otherwise.

For quick local tests, run `python build_wheels.py --skip-repair <conda-env>` to save the raw wheel directly to `wheelhouse/`.

Python docstrings come from Doxygen comments in the public C++ headers. In a binding, use `HF_DOC(hotfish::Type::member)` or supply a parameter list such as `HF_DOC(hotfish::Window::cursorMode, "(CursorMode)")` to select an overload. With Doxygen installed, building `_hotfish` also updates the checked-in docstring header, even when `HOTFISH_BUILD_DOC` is off. Include any header changes in your commit so builds without Doxygen use the same docstrings. To refresh just the header, run:

```bash
cmake --build build --target update-python-docstrings
```

The teapot demo uses `hotfish.linalg` for its camera and model transforms. The module exposes `Vec2f`, `Vec3f`, `Vec4f`, and `Mat4f` with Python buffer support. Matrix indexing and uniform data are column-major.

```bash
PYTHONPATH=build/python python samples/teapot.py --canvas
```

## Mesh editing

Run `PYTHONPATH=build/python python samples/markdown_editor.py` to edit a multiline Markdown note with bold and italic toolbar buttons. [Sample source](samples/markdown_editor.py)

Try the [Python CSG editor](samples/csg_editor.py) with `PYTHONPATH=build/python python samples/csg_editor.py`. Add boxes, spheres and cylinders, then use the world-axis handles to move, rotate, or scale the selected solid. Pick a second solid with **Pick B** or Shift-click, then apply **Union**, **Intersect**, or **Subtract** (A minus B). **Export glTF** writes the visible solids to a self-contained text `.gltf` file.

Use `mesh.edit()` to start an owning edit. In C++ you can also construct one with `hotfish::geom::MeshEdit{mesh}`. The operators `|`, `&`, and `-` compute union, intersection, and difference. Each operation returns a new edit, leaving the input meshes available. Call `finish()` once to consume the edit and get the mesh back.

```python
from hotfish import geom, pyscene

body = geom.PolygonMesh.cuboid(2, 2, 2)
cutter = geom.PolygonMesh.cuboid(1, 1, 1).to_triangle_mesh()
result = (body.edit() - cutter).finish()
scene = pyscene.Scene()
mesh = scene.add_mesh(result)
```

An edit returns the mesh type it started with. Both mesh types work as operands. For output face provenance, call `geom.boolean(left, right, geom.BooleanOp.DIFFERENCE)`. This returns the mesh and a source operand and face index for each output face. The index refers to a polygon or triangle on that operand. Mixed operands produce a `PolygonMesh` through this function.

Solid Booleans take closed, consistently oriented surfaces that bound a volume without self-intersections. A result can contain multiple connected components or be empty. Outputs carry normals and UVs across cuts, and integer `material` and `material_id` face attributes follow their source face. Use a `TriangleMesh`'s `topology_vertices` to share topology across coincident render vertices with distinct attributes.

An edit can apply any invertible affine `Mat4f` with `transform()`, or use `translate()`, `rotate(axis, radians)`, and `scale()`. Reflections correct face winding and update normal and tangent directions. Use `flip_orientation()` to explicitly reverse a surface, and `recompute_normals()` to refresh its shading normals.

```python
moved = result.edit().scale((-1, 1, 1)).translate((2, 0, 0)).finish()
report = moved.validate_solid()
if report:
    positive, negative = moved.edit().split_by_plane((1, 0, 0), 2)
    half = positive.finish()
    print(half.bounds.min, half.signed_volume())
```

`validate_solid()` reports topology problems, inconsistent shell orientation, and geometric face crossings or overlaps. `orient_solid()` can repair winding on orientable closed surfaces and accounts for nested cavities. `weld(tolerance=0)` uses exact positions by default. A positive tolerance snaps vertices to a nearby representative and retains UV and normal seams. `connected_components()` extracts edge-connected surfaces, including cavity boundaries as separate components. `signed_volume()` measures oriented volume on closed surfaces.

The plane equation is `dot(normal, point) = offset`. `split_by_plane()` returns the capped positive and negative edits in that order. `clip_by_plane()` keeps just the capped positive side. New caps have planar UVs and a Boolean `cap` face attribute. Use the same operations in C++ with `validateSolid()`, `orientSolid()`, `connectedComponents()`, `signedVolume()`, `splitByPlane()`, and `clipByPlane()`.

Source builds fetch pinned releases of Manifold for mesh Booleans and Zstandard for Blender import. For offline builds, point `FETCHCONTENT_SOURCE_DIR_MANIFOLD` and `FETCHCONTENT_SOURCE_DIR_ZSTD` at local checkouts of the pinned versions.

## Python mesh BVHs

Build a BVH once, then call `refit(positions)` when a triangle or polygon mesh changes pose.
The BVH owns its geometry and preserves face indices across refits. Supply the new positions in
the original vertex order. Build a new BVH if the mesh connectivity changes.

```python
mesh = geom.PolygonMesh.cuboid().to_triangle_mesh()
tree = mesh.bounding_volume_hierarchy()
tree.refit([(x + 2, y, z) for x, y, z in mesh.positions])
hit = tree.intersect((2, 0, 3), (0, 0, -1))  # (face index, ray parameter), or None
```

`refit` also accepts native float32 buffers shaped `(vertex_count, 3)` or `(3 * vertex_count,)`.
For skinned positions copied to a host-visible buffer, wait for the copy to finish and pass
`memoryview(buffer.get_data(offset, byte_size)).cast("f")`. Positions and queries must use the same coordinate space.

## Signed distance fields

Bake a closed, oriented `PolygonMesh` or `TriangleMesh` into a `geom.SignedDistanceField`. Voxel size controls how much detail the grid captures. Distances are negative inside the solid. Extra padding reserves space for extracting outward offsets.

```python
from hotfish import geom

mesh = geom.PolygonMesh.cuboid(1, 1, 1)
field = geom.SignedDistanceField.from_mesh(mesh, voxel_size=0.025, padding=0.1)
distance, gradient = field.sample((0.55, 0, 0))
clearance_mesh = field.to_mesh(offset=0.05)
```

`sample()` returns the trilinear distance and its gradient, with coordinates clamped to the grid. `to_mesh()` returns a new triangle mesh with normals. Its geometry approximates the sampled surface at the chosen resolution. Extraction requires the surface to fit inside the grid by default. Use `allow_open=True` to inspect a cropped grid. Existing float32 grids can be passed as contiguous buffers to `SignedDistanceField(origin, size, voxel_size, values)`. The size is in x, y, z order and the buffer has shape `(nz, ny, nx)`.

For Vulkan, `tensor.SignedDistanceSampler(resources, field)` uploads the grid once. Call `sampler.run(device, points.view, samples.view)` or `sampler.record(frame, points.view, samples.view)` with packed float32 tensors of shape `(N, 3)` and `(N, 4)`. Each output row contains the distance followed by the three gradient components. The corresponding C++ types are `geom::SignedDistanceField` and `tensor::SignedDistanceSampler`.

The Python cloth samples can bake bone-local convex proxies from the imported character's skin weights. With `--show-colliders`, Space toggles the collider surfaces and Up and Down step through clearance levels used by both the cloth and the preview.

```sh
PYTHONPATH=build/python python doc/tutorial/examples/cloth_ogc.py \
    --character samples/basic-male-cc.blend --show-colliders
```

The cloth examples call `geom.SignedDistanceField.from_mesh()` at startup on the sphere mesh or the character’s bone-local hulls. Use `--voxel-size` to adjust the grid spacing. Pass `--fields samples/basic-male-collision.sdf` with `--character` to load the original cloth bake.

In `cloth_ogc.py`, use `--stage fold` to see cloth-on-cloth friction and floor stiction. Adjust cloth-on-cloth friction with `--self-friction` (default `0.65`) and floor grip with `--floor-friction` (default `0.8`). A coefficient of `0` disables friction for that contact.

## Smoothed particle hydrodynamics

Run [the glass bowl sample](samples/sph_bowl.py) with `PYTHONPATH=build/python python samples/sph_bowl.py`. Drag to orbit, press Space to pause, R to reset or D to toggle diffraction. Add `--duck` to drop the [rubber duck](samples/duck.blend) into the water and exercise two-way particle forces and swept rigid contacts. See [choosing a solver](doc/python/physics.rst#choosing-a-solver) for the differences between AVBD and differentiable rollouts. Use `--headless --frames 52 --output bowl.ppm` to capture the splash without a window.

The [particle neighbourhood API](doc/python/physics.rst#point-particles-and-neighbourhoods) lets tensor programs share a GPU point index. The bowl uses one neighbour sum for density and a second for pressure and viscosity. The ray tracer reads the resulting tensors directly.

## Release checks

Every branch push and pull request runs the Linux source tests with software Vulkan and builds the documentation. Both use the same CMake build and Python bindings. The workflow checks the generated docstrings and sample archives, builds the C++ and Python references, and publishes the site after a successful run on `main`. [Linux source tests and documentation](.github/workflows/tests.yml)

To build one platform, open its workflow in GitHub Actions, select **Run workflow** and choose a branch. Each platform has its own status, logs and artifacts.

- [Linux wheels and SDK](https://github.com/dkturner/hotfish/actions/workflows/distribution.yml)
- [macOS wheels with MoltenVK](https://github.com/dkturner/hotfish/actions/workflows/macos.yml)
- [Windows wheels](https://github.com/dkturner/hotfish/actions/workflows/windows.yml)

Pushing a `v*` tag or publishing a GitHub Release for one starts all three workflows independently. Doing both starts two sets of builds. Each workflow reads the CMake package version and verifies that a release tag matches it before starting its build matrix.

Each platform checks the installed wheel's license notices and stub exports, then runs Pyright on the stubs and a small client. The headless tests cover B-spline elements, garment contact, Blender and glTF tangent-space shading, ShaderGraph modifiers and shadow pixels in both lighting modes. Windowed runs also open the shadows sample in each mode, test render-to-tensor and run the downloadable showcase.

The Linux workflow builds a separate [C++ consumer](tests/sdk_consumer) against the packaged SDK. It compiles a layered PBR shader, checks sensor tensors, samples a spline panel with fixed and weighted pins, dispatches an energy derivative, builds a software ray scene and records a physics step.

To repeat the checks on Linux, use an existing CMake build with tests and samples enabled, an installed wheel in a clean virtual environment, and Vulkan validation layers. The Canvas grapheme editing and drag tests run on a dedicated virtual display and require `xvfb`, `xauth`, `x11-utils` and `libxtst6` on Ubuntu. Install `packaging` in the Python environment used for the version command. `--tag` can verify an intended release tag before pushing it.

```sh
python doc/package_examples.py --check
version=$(python tests/release_checks.py version)
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
xvfb-run -a python tests/release_checks.py ctest build
path/to/venv/bin/python -m pip install -r tests/requirements-wheel.txt
xvfb-run -a path/to/venv/bin/python -I -B tests/release_checks.py wheel --version "$version"
```

CTest and the wheel checks extract the sample ZIPs into temporary directories. They run background loading, the jelly cube, the spline skirt, inverse fabric identification, the belted poncho and the fragment material gallery. The poncho run checks startup and contact data over three frames. Use [the poncho benchmark](samples/benchmark_poncho.py) for a longer walk. To test just the downloads against a source build, run the command below. Add `--require-separate-queue` to verify uploads use a second Vulkan queue on hardware that supports it. Use `--adapter UUID` to select a device.

```sh
PYTHONPATH="$PWD/build/python" python tests/release_checks.py samples
```

On a machine with a matching NVIDIA Vulkan and CUDA device, install CUDA-enabled PyTorch and run the hardware checks below. They test the headless PyTorch-to-Vulkan-to-PyTorch render path and the neural-field sample. The same checks run with `wheel --cuda` for an installed wheel.

```sh
PYTHONPATH="$PWD/build/python" python tests/release_checks.py cuda
```

### Articulated physics release checks

Use a Python environment with the candidate wheel installed. The `torch` and `tensorflow` cases also need the named framework in that environment. They can run in separate environments. On Linux, set `software_vulkan` to the path of your Mesa lavapipe driver manifest.

```sh
version=$(python tests/release_checks.py version)
software_vulkan=/usr/share/vulkan/icd.d/lvp_icd.json
VK_DRIVER_FILES="$software_vulkan" python -I tests/release_checks.py physics forward --version "$version"
VK_DRIVER_FILES="$software_vulkan" python -I tests/release_checks.py physics torch --version "$version"
VK_DRIVER_FILES="$software_vulkan" python -I tests/release_checks.py physics tensorflow --version "$version"
```

The forward case checks five-second replay, sustained floor contact, joint limits, and batched GPU feedback. It compares accelerated rigid and deformable contact with a direct scan, then forces a late-substep overflow to verify batched rollback and retry. The framework cases compare gradients with centered finite differences for a wheel on plane and SDF floors and for two-way rigid contact against an elastic shell and solid. The coupled cases check motor, friction, and elastic stiffness gradients over 24 steps at 1/600 s per step. Grazing contact and changes in the closest feature can make finite differences sensitive to step size.

Run the same gradients and a headless CUDA feedback loop on an NVIDIA Vulkan and CUDA device with GPU-enabled framework builds. Pass `--adapter UUID` to select a device on a multi-GPU system.

```sh
python -I tests/release_checks.py physics torch --cuda --version "$version"
python -I tests/release_checks.py physics tensorflow --cuda --version "$version"
```

The `wheel` release check also runs the forward case. To run a case against a source build, use `PYTHONPATH="$PWD/build/python" python tests/release_checks.py physics forward` with the Python interpreter that matches the build.

### Radeon hardware checks

On Ubuntu, install Mesa's RADV driver, the Vulkan diagnostic tools, and the validation layer. [Ubuntu Mesa drivers](https://packages.ubuntu.com/resolute/mesa-vulkan-drivers)

```sh
sudo apt-get install -y mesa-vulkan-drivers vulkan-tools vulkan-validationlayers
```

Run the checks from an X11 session with DRI3. Set `radeon_vulkan` to the Radeon ICD manifest on your system and confirm `vulkaninfo` reports a device with vendor ID `0x1002` and the `VK_LAYER_KHRONOS_validation` layer.

```sh
radeon_vulkan=/usr/share/vulkan/icd.d/radeon_icd.json
VK_DRIVER_FILES="$radeon_vulkan" vulkaninfo --summary
version=$(python tests/release_checks.py version)
VK_DRIVER_FILES="$radeon_vulkan" \
  VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT \
  path/to/venv/bin/python -I -B tests/release_checks.py wheel --version "$version"
```

Use a virtual environment with the candidate wheel installed. The release check runs the headless and windowed binding tests, the 120-frame showcase from the downloadable ZIP, and the forward physics checks. Even with `--headless`, it simulates the duck in the SPH bowl, recovers a known rod stiffness and checks a software ray-query image.

## GPU selection

`direct.Device.adapters()` lists the physical Vulkan adapters visible to Hotfish. Pass an adapter UUID as `adapter=` to `direct.Device` or `direct.Window` to select it explicitly. The selected adapter is available as `device.adapter`.

```python
from hotfish import direct

adapters = direct.Device.adapters()
for adapter in adapters:
    print(adapter.name, adapter.uuid)

device = direct.Device(graphics=True, adapter=adapters[0].uuid)
sharing = device.cuda_sharing
print(sharing.device_index, sharing.unavailable_reason)
```

`cuda_sharing.device_index` is the matching CUDA ordinal, or `None` when sharing is unavailable. `unavailable_reason` reports the failed capability or device match. A window also needs presentation support on the chosen adapter. The neural-field sample and the CUDA release check accept `--adapter UUID`.

## Changing a scene after creating its render graph

A render graph draws every technique in one subpass. Each drawable keeps a list of its draws, which the graph builds from the scene once, so a frame binds each pipeline once and does not walk the scene. Moving a transform, adding or removing a child, or applying another material to a mesh updates the list on the next draw. A change that needs a mesh, material, technique, skin, or light that the graph was not created with raises an error from `draw`: create a new graph for it. Material parameters and textures are read when the graph is created.

## Rendering to textures

`ResourceGroup.allocate_image(width, height)` creates a fixed-size color texture for rendering and sampling. Pass it to `add_render_pass(target=image)`. For a cubemap, allocate a square image with `cubemap=True` and select a `CubeFace` on each `frame.render_pass(pass, face)` call. Image-backed passes default to one sample. Use `add_render_pass(image, direct.MultisampleLevel.X4)` for 4× MSAA with automatic colour resolve. The target has one mip level.

Record the producing passes before the consuming draws. Bind the image with `DescriptorSetBuilder.add_texture()` and use `sampler2D` or `samplerCube` in the consuming fragment shader. Direct inserts barriers and layout transitions, including when a later frame redraws the same image. Render each cubemap face before sampling its contents. Sampling the pass's own color target is rejected.

The mirror sample captures a rotating cube and checkerboard floor from the reflected camera into all six faces. The display pass samples that cubemap on the mirror.

```sh
cmake --build build --target cubemap_mirror
build/samples/cubemap_mirror
```

### Render to a tensor

Use `direct.Device(graphics=True)` to render images without a display. Each headless render pass needs an explicit image target. `tensor.copy_from_image()` copies an offscreen `RGBA_FLOAT32` image directly into a packed `float32` tensor on the GPU. The tensor has shape `(height, width, 4)` in RGBA order, with the top row first. Values retain the render target's floating-point range.

```python
import torch

from hotfish import direct, tensor

width, height = 640, 480
device = direct.Device(graphics=True)
resources = device.add_resource_group()
color = resources.allocate_image(width, height, format=direct.ImageFormat.RGBA_FLOAT32)
capture = resources.add_render_pass(color)
graph, drawable = scene.create_drawables(resources, [node], render_pass=capture)
pixels = tensor.Tensor(resources, (height, width, 4), cuda_shared=True)

with direct.DrawScope(device) as frame:
    drawable.draw(frame)
    tensor.copy_from_image(frame, color, pixels.view)

with pixels.external_access() as shared:
    rgba = torch.from_dlpack(shared)
    rgb = rgba[..., :3]
    mean_rgb = rgb.mean(dim=(0, 1))
```

The copy ends the active pass. You can record a Hotfish tensor program or start another render pass immediately afterward in the same frame. Ordinary device tensors work for Vulkan-only consumers. Use `cuda_shared=True` for a CUDA DLPack consumer and access the shared tensor after the frame is submitted. For host readback, allocate the tensor with `host_visible=True`, call `done = frame.submit()` inside the scope, and call `done.wait()` before reading the buffer.

The same offscreen capture works in `DrawScope(window)` for applications that also present to a display. Create the window with `direct.Window(...)` and allocate the capture resources on that window or one of its resource groups.

## Canvas overlays on a window

With a scene graph, create the graph first and pass it to `canvas.CanvasRenderer(document, graph)` before drawing. Canvas appends its layer and composite after the graph's scene subpass.

`canvas.CanvasRenderer(document, window)` creates the scene, Canvas layer, and composite subpasses. Attach a configured graphics pipeline to `ui.render_pass` to draw into the scene subpass. Binding that pipeline selects the subpass for direct draw commands.

```python
ui = canvas.CanvasRenderer(document, window)
pipeline = pipeline_builder.attach(ui.render_pass)

with direct.DrawScope(window) as frame:
    ui.update(frame, bindings)
    frame.pipeline(pipeline)
    frame.draw_vertices(3)
    ui.draw(frame)
```

Set `multisample_level` on the renderer to enable MSAA. Use `ui.scene_subpass` to set the scene clear color before rendering, or pass your own scene, layer, and composite subpasses for a custom render pass. The C++ equivalents are `CanvasRenderer(document, window)`, `renderPass()`, and `sceneSubpass()`.

## Canvas fonts

See the [Canvas CSS reference][canvas-css] for supported selectors and style properties.

Hotfish uses a single-font MSDF atlas image and its matching `msdf-atlas-gen` JSON. Use an RGB PNG with a symmetric distance range. The JSON must describe the same image dimensions and contain Unicode glyph entries, font metrics, and the glyphs' plane and atlas bounds where applicable. Kerning is optional. Hotfish supports both `top` and `bottom` Y origins and samples the image as linear distance data.

Generate a pair from a TTF with printable ASCII, `é`, and the replacement character. Extend the character set to cover the text your UI will display. `-size` sets the atlas sampling resolution in pixels per em. CSS `font-size` sets the rendered size in virtual canvas units. [msdf-atlas-gen options and character set syntax](https://github.com/Chlumsky/msdf-atlas-gen#glyph-configuration)

```sh
printf "[0x20, 0x7e]\n'é'\n0xfffd\n" > charset.txt
msdf-atlas-gen -font MyFont.ttf -charset charset.txt -type msdf -format png \
  -size 40 -pxrange 4 -yorigin top -imageout MyFont.png -json MyFont.json
```

Register the pair under the name you want to use in CSS. Both `Canvas.add_font` and `CanvasRenderer` accept a pair of paths or a pair of streams. In C++, use `std::istream&` for streams. In Python, the image stream must return bytes and the metrics stream can return bytes or text.

```python
from hotfish import canvas

document = canvas.Canvas.load("ui.xml")
document.add_font("Interface Serif", "MyFont.png", "MyFont.json")

with open("Mono.png", "rb") as atlas, open("Mono.json", encoding="utf-8") as metrics:
    document.add_font("Interface Mono", atlas, metrics)

ui = canvas.CanvasRenderer(document, window)
```

```css
canvas { font-size: 20px; }
text { font-family: "Interface Serif", sans-serif; }
.code { font-family: "Interface Mono", sans-serif; }
```

`font-family` inherits from the parent, including from the `canvas` rule. Names match without regard to ASCII case. For each glyph, Canvas tries the named families in order, then the default atlas. The bundled Open Sans is the default and can also be selected by name. Passing an atlas pair to `CanvasRenderer` overrides its default font. An existing renderer picks up new or replaced families on its next update.

## Canvas text input

Bind a single-line field to a property with `<input value="${...}">`. Edits are written during `CanvasRenderer.update`, so other nodes that read the property show the new value in the same frame.

```xml
<canvas vsize="320,100" stylesheet="form.css">
  <input position="12,12" size="240,30" value="${user.name}" placeholder="Name" />
  <text position="12,58" size="296,24">Hello, ${user.name}</text>
</canvas>
```

```css
input { background: #f2f5ff; color: #182038; font-size: 16px; border-radius: 5px; }
input:focus { border: 1px solid #506fff; }
```

In Python, pass a mutable dictionary, `PropertyBag`, or an object with writable attributes to `update`. For the example above, start with `bindings = canvas.PropertyBag(user={"name": ""})`. Create fields in code with `document.add_text_input("user.name", position=(12, 12), size=(240, 30), placeholder="Name")`. In C++, use `parent.add<TextInput>().valueBinding = "user.name"` and pass a `PropertyBag` or define `setProperty(T&, std::string_view path, std::string_view text)` next to the application's `property` overload. The writer receives the full dotted path and the new UTF-8 text. Intermediate objects must exist. The Python method `binding_requirements()` marks edited properties as writable.

Click to place the caret, or use Tab and Shift+Tab to move between fields. The field supports arrows, Home, End, Backspace, Delete, Shift selection, and Ctrl/Cmd+A, C, X, and V. Enter and Escape leave the field with its current value. Cursor movement steps through Unicode code points. Pasting line breaks inserts spaces.

## Canvas sliders

A slider accepts a literal or bound number between `0.0` and `1.0`. The default value is `0.0` and the default orientation is horizontal. Horizontal values increase to the right and vertical values increase upward.

```xml
<canvas vsize="320,180">
  <slider position="12,12" size="240,24" value="${audio.volume}" onchange="${setVolume}"/>
  <slider position="276,12" size="24,140" orientation="vertical" value="0.5"/>
</canvas>
```

Click or drag to change the value. Use Tab to focus the slider, arrow keys to adjust the value by `0.01`, and Home or End to jump to an endpoint. Each user-driven change writes the new float to the bound property before calling `onchange`. A literal value is maintained by the renderer. Changes to the bound value from the application update the slider on the next frame.

In Python, register the callback through `renderer.update(frame, bindings, events={"setVolume": on_change})`, where `on_change(value)` takes one float. In C++, use `PropertyBag::setEventHandler("setVolume", callback)` or define `ValueHandler changeHandler(const T&, std::string_view name)` alongside your binding functions. A custom C++ model can provide `setProperty(T&, std::string_view path, float value)` to make the binding writable.

## Canvas buttons, checkboxes, and scroll panels

```xml
<canvas vsize="320,240">
  <button position="12,12" size="100,28" onclick="${reset}" disabled="${ui.busy}">Reset</button>
  <checkbox position="126,12" size="175,28" checked="${ui.showGrid}" onchange="${gridChanged}">Show grid</checkbox>
  <scroll-panel position="12,52" size="296,176" content-size="296,360">
    <text position="8,8" size="272,22">Simulation notes</text>
    <button position="8,-12" size="116,28" onclick="${clearNotes}">Clear notes</button>
  </scroll-panel>
</canvas>
```

Click a button or press Enter or Space while it has focus to call its `onclick` handler with no arguments. A checkbox toggles in the same way and writes a true or false value to its `checked` binding before calling `onchange(new_value)`. `checked` defaults to false and can be a literal. Both controls accept a literal or bound `disabled` flag and interpolate text bindings in their captions.

A scroll panel clips its children to its viewport and scrolls along each axis that overflows. It infers the content size from visible children's positions and sizes. Use `content-size` to define the scrollable coordinate space explicitly, including the right and bottom edges used for negative positioning. Use the wheel or trackpad, drag a scrollbar, or focus the panel with Tab and use the arrows, Page Up, Page Down, Home, or End.

In Python, pass callbacks in the `events` dictionary and create controls with `add_button`, `add_checkbox`, and `add_scroll_panel`. In C++, use `PropertyBag::setEventHandler` for button callbacks and `PropertyBag::setCheckHandler` for callbacks that receive the checkbox state. Custom C++ models can write checkbox values through `setBooleanProperty(T&, std::string_view path, bool value)`.

## Canvas active groups

Use `active-group="${selectedGroup}"` with a literal `active-key` to give matching elements the `active` class. An application callback can update the shared key, and CSS can highlight selectors or show the matching panel. See the [active-group XML and CSS example](doc/canvas-css.md#active-groups).

## Canvas grids

```xml
<canvas vsize="320,120">
  <grid position="12,12" size="296,94" columns="auto 1fr" rows="26 28 28" gap="6">
    <text column-span="2">Settings</text>
    <text>Volume</text>
    <slider value="${settings.volume}"/>
    <text grid-row="3" grid-column="1">Grid lines</text>
    <checkbox grid-row="3" grid-column="2" checked="${settings.showGrid}">Show</checkbox>
  </grid>
</canvas>
```

`columns` and `rows` are space-separated lists of fixed lengths in virtual units, `auto` tracks sized from their contents, or `fr` tracks that divide the remaining space by weight. Fixed lengths may include `px`. A single `gap` applies in both directions. A two-value gap gives the row gap first and the column gap second. The default is one flexible column with content-sized rows, and additional tracks created by placement are content-sized.

Position a child with the one-based `grid-column` and `grid-row` attributes. Use `1 / span 2` or `1 / 3` to occupy two tracks starting on the first. `column-span` and `row-span` also work with automatic placement. Canvas reserves fully specified cells first, places partially specified children along their free axis, then fills remaining cells in XML order, left to right and top to bottom. Hidden children keep their cells.

Each child uses its assigned cell or span as its coordinate space. Its usual `position` and `size` attributes can offset or inset it within that area, and the grid clips drawing and input to the assigned area. Use the `grid` CSS selector to style the container like a rectangle.

In C++, add a `Grid` and configure its `columns`, `rows`, and `gap`. Set `gridColumn` and `gridRow` on its children. In Python, use `add_grid`, `GridTrack`, and `GridPlacement` with the children's `grid_column` and `grid_row` attributes. The programmatic `gap` pair is horizontal, then vertical.

## Canvas plots

Bind `<plot>` to an ordered list of records in the data you pass to `CanvasRenderer.update`. Axis sources, point coordinates, and scatter labels use paths relative to each record.

```xml
<canvas vsize="560,280">
  <plot position="12,12" size="536,256" data="${samples}">
    <axis name="X" source="${step}" label="Training step"/>
    <axis name="Y" source="${loss}" label="Loss"/>
    <area points="${step},${loss}"/>
    <line points="${step},${loss}"/>
    <scatter points="${step},${loss}" label="Step ${step}, loss ${loss}"/>
  </plot>
</canvas>
```

For example, pass `{"samples": [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 0.8}]}` in Python. The plot recalculates its linear scales, grid, and rounded tick labels as the data changes. An axis declaration adds its source field to the scale and sets the title. Omit it to scale from the visible series alone, or use `label=""` to hide just the title.

Set `formatter="${formatPopulation}"` on an axis to format its tick labels. Add a callable
at that path in the update data, alongside the plot data. The callable receives a numeric tick and
returns a string. For example, use `lambda value: f"{value:,.0f}"` to display `18,000`.
You can also assign the callable directly to `axis.formatter` in C++ or Python. Formatting changes
the displayed labels while the plot uses the original numeric values for positioning and scaling.

In the HTML editor's Preview data tab, provide an `Intl.NumberFormat` configuration at the same
path, such as `"formatPopulation": {"locale": "en-US", "options": {"maximumFractionDigits": 0}}`.

Series draw in XML order. Lines and areas connect records in list order, areas fill to zero by default, and
`<scatter>` draws independent markers. A missing or non-finite coordinate leaves a gap in a line or
area and omits the scatter point.

### Bars, columns, and named series

`<bar>` takes a numeric X coordinate and a categorical Y coordinate. `<column>` takes a categorical
X coordinate and a numeric Y coordinate. Use one bar orientation per plot. Categories run from
top to bottom for bars and left to right for columns. Canvas merges the series' category orders,
inserting missing categories where the other series place them. Ties and contradictory orders use
first-seen order.

```xml
<plot data="${population}">
  <axis name="X" source="${people}" label="Population"/>
  <axis name="Y" source="${ageBand}" label="Age"/>
  <bar points="${people},${ageBand}" series="${group}" stack="population"/>
</plot>
```

Use the same `stack` name on bars or columns that should share a stack. Positive and negative
values build independently from zero, so signed counts can form a population pyramid. Omit
`stack` for side-by-side series. Each bar series uses its last finite record for any repeated
category.

Areas also accept a named `stack`. Their filled bands follow the totals of the earlier areas in
the same stack. Canvas interpolates between samples where series use different positions and
keeps explicit data gaps open. Positive and negative areas build separately from zero. Area
stacks and bar or column stacks are independent.

The optional `series` binding groups records by name for bars, columns, lines, areas, and scatter.
Each named line or area connects only its own records. Names appear in mark tooltips and can be
matched by CSS. The optional `label` accepts record bindings for custom tooltip text.
[Canvas CSS reference][canvas-css]

### Pie and doughnut charts

Each `<pie>` in a plot draws a ring. Its `points` bind a category and a numeric weight per
record. Positive finite weights divide the ring clockwise from twelve o’clock in record order.
Each ring has its own total.

```xml
<plot size="240,240" data="${budget}">
  <pie points="${category},${planned}" outer-radius="48%"/>
  <pie points="${category},${actual}" inner-radius="55%" outer-radius="88%" outset="${offset}"/>
</plot>
```

For example, bind `budget` to records such as
`{"category": "Travel", "planned": 30, "actual": 25, "offset": 8}`.
Radii accept percentages or fractions of half the shorter plot dimension and default to 0 and 1.
`outset` is a distance in virtual canvas units, given as a literal or a per-record binding.
It translates that slice along its angular midpoint. Leave room at the edge for outsets to stay
inside the plot.

Categories share colors across rings. Use `pie[series="Travel"]` to style a category. When a
`series` binding groups a pie's records, each group gets an equal-width concentric ring within
the specified radii, in first-seen order, and the selector matches the group name.
Pie plots contain only pie series. Hover a slice to see its category and value or supply a custom
`label` with record bindings.

In Python, `plot = ui.add_plot("budget", size=(240, 240))` creates the plot, and
`plot.add_pie(("category", "actual"), inner_radius=.55, outer_radius=.88, outset="offset")`
adds a ring using the same records.

## Tensor compute

Tensor expressions hold uint8, int32, uint32, float16, bfloat16, or float32 elements, with NumPy-style broadcasting, strided inputs, and packed outputs. Float16 and bfloat16 store two bytes per value and compute in float32. Use `tensor.cast` to combine different integer types or mix integers with floats. Python numbers adopt the type of the expression they combine with. A program specializes on dtypes and on fixed extents, and accepts new buffers, strides, run-time extents, and scalar parameters on each run. Buffer offsets follow the device's storage-buffer alignment. Outputs must have byte ranges disjoint from all other bindings.

```python
from struct import pack, unpack
from hotfish import direct, tensor

device = direct.Device()
x = tensor.input("position", (3,))
dt = tensor.parameter("dt")
next_x = tensor.compile(device, inputs=[x, dt], outputs=[x + 2 * dt])
positions = tensor.Tensor(device, (3,), host_visible=True)
result = tensor.Tensor(device, (3,), host_visible=True)
positions.view.buffer.set_data(0, pack("=3f", 1, 2, 3))
next_x.run(device, [positions.view, 0.25], [result.view])
print(unpack("=3f", result.view.buffer.get_data()))
```

`Program.run` submits the compute batch and waits for it to finish. Use `Program.submit` or `Sequence.submit` to return a completion handle immediately. For a custom shader, `device.submit_compute()` takes the same bindings and push constants as `device.dispatch()`. Use the handle's `ready()` method to poll or `wait()` before reading or modifying the allocation on the host.

Hotfish orders GPU work on the same device queue using the access declarations. `ComputeBinding` declares a buffer range and `READ`, `WRITE`, or `READ_WRITE`. Compiled tensor programs supply those declarations automatically. Draws declare reads through their vertex, index, and descriptor buffer bindings. Overlapping accesses with a writer introduce a dependency. Read-only and disjoint accesses can proceed without a buffer barrier between them. Host access and external CUDA handoffs use their own synchronization.

`Program.record` and `frame.dispatch()` close the active render pass before recording compute. Select a pass or bind a graphics pipeline to continue rendering. The C++ `rigidbody` sample feeds a custom shader's output into a fused Euler program and binds the new positions as SceneGraph vertex data. Build and run it with `cmake --build build --target rigidbody` and `build/samples/rigidbody`.

### Indexed expressions

For `n` particles and `e` springs, an `(e, 2)` index tensor stores the two endpoints of each spring. Gather positions by index, reduce each displacement to its length, and scatter the force back to the particles.

```python
from hotfish import DType, tensor

x = tensor.input("position", (n, 3))
edges = tensor.input("edges", (e, 2), dtype=DType.uint32)
rest = tensor.parameter("rest")
stiffness = tensor.parameter("stiffness")
a, b = edges[:, 0], edges[:, 1]
d = x[b] - x[a]
length = tensor.norm(d, axis=1)
force = (stiffness * (length - rest))[:, None] * d / tensor.maximum(length[:, None], 1e-6)
net_force = tensor.scatter_sum(a, force, size=n) - tensor.scatter_sum(b, force, size=n)
springs = tensor.compile(device, inputs=[x, edges, rest, stiffness], outputs=[net_force])
```

Bind the edges with a `Tensor` or `TensorView` of dtype `DType.uint32`. The output can feed an Euler program through the same GPU buffer. C++ provides `select` and `unsqueeze` for the fixed column and size-one axis operations used here.

Gather replaces the leading axis with the index shape and yields zero for out-of-range indices. Scatter replaces a matching prefix of the values shape with one destination axis, sums repeated destinations, and skips out-of-range indices. Floating-point scatter sums may vary slightly with GPU accumulation order. `Program.shaders` lists generated GLSL in execution order.

### Math, shapes, and contractions

Elementwise functions include `exp`, `log`, `sin`, `cos`, `tanh`, `abs`, `sqrt`, `floor`, `pow` (or `**`), `atan2`, `minimum`, `maximum`, and `where`. The comparisons `less`, `greater`, and `equal`, and the operators `<` and `>`, return float32 masks. `sum`, `mean`, `amax`, `amin`, and `norm` reduce one axis. `reshape`, `permute`, and `transpose` rearrange elements, and `matmul` (or `@`) and `einsum` contract floating-point operands. All of these propagate gradients.

```python
a = tensor.input("a", (8, 3, 4))
b = tensor.input("b", (4, 5))
scores = a @ b  # the same as tensor.einsum("bij,jk->bik", a, b)
shifted = tensor.exp(scores - tensor.amax(scores, axis=-1)[:, :, None])
softmax = shifted / tensor.sum(shifted, axis=-1)[:, :, None]
columns = softmax.reshape(8, -1).transpose()  # shape (15, 8)
```

Each contraction result is a serial loop over the summed labels. This suits the small per-element products common in simulation, such as 3×3 transforms. It does not use tiled matrix multiplication for large dense products. `tensor.constant(values)` embeds a NumPy array in a program, and `tensor.full(shape, value, dtype)` fills a shape with one value.

### Run-time extents

Name an extent with a string to resolve it from the bound views on every run. A single program then serves any number of rows.

```python
points = tensor.input("points", ("n", 3))
weights = tensor.input("weights", ("n",))
centroid = tensor.sum(points * weights[:, None], axis=0) / tensor.sum(weights, axis=0)
program = tensor.compile(device, [points, weights], [centroid, tensor.mean(points, axis=0)])
```

Every extent with the same name must have the same size in one run. A named extent broadcasts only against itself or 1. Indexing with an integer, `stack`, and `reshape` with `-1` need fixed extents on the axes they use. Programs grow their temporary storage for the largest run so far. In C++, `tensor::dim("n")` makes the same extent. `as_torch` and `as_tensorflow` accept named extents, and TensorFlow sees them as `None`.

### Ordered updates to persistent state

Bind compiled programs to buffers and scalars with `Sequence.append`. Each stage sees writes from earlier stages. Repeating a sequence reuses the same storage, including temporary buffers. The two stages below read persistent positions and then write the result back to the same allocation.

```python
next_positions = tensor.Tensor(device, (3,))
publish = tensor.compile(device, inputs=[x], outputs=[x])
step = tensor.Sequence()
step.append(next_x, [positions.view, 0.25], [next_positions.view])
step.append(publish, [next_positions.view], [positions.view])
step.run(device, repetitions=8)
```

`Sequence.run` submits all repetitions in one batch. Use `step.record(frame, repetitions=8)` before the first render pass to make the new positions available to rendering in the same frame. In C++, `hotfish::tensor::Sequence` exposes the same `append`, `run`, and `record` methods. Keep the device and bound buffers alive. Each program's output regions must be disjoint from its inputs and other outputs. Use a temporary and a later stage when a computation needs to read and then overwrite persistent state.

### Conditional and iterative steps

`append_if(condition, body)` appends a copy of another sequence that runs only when the first element of `condition` is nonzero. `append_while(condition, body, max_iterations)` repeats the body while the condition holds, testing before each pass. The GPU reads the condition when the step is reached, so earlier steps and the body itself can write it. The host is not involved between passes.

```python
residual = tensor.input("residual", (n,))
check = tensor.compile(device, [residual], [tensor.reshape(tensor.greater(tensor.amax(residual, axis=0), 1e-4), (1,))])
iterate = tensor.Sequence()
iterate.append(relax, [state.view], [scratch.view, errors.view])
iterate.append(publish, [scratch.view], [state.view])
iterate.append(check, [errors.view], [unconverged.view])
solve = tensor.Sequence()
solve.append(check, [errors.view], [unconverged.view])
solve.append_while(unconverged.view, iterate, max_iterations=50)
solve.run(device)
```

The condition is a float32, int32, or uint32 view whose offset meets the storage-buffer alignment. Each of the `max_iterations` passes is recorded as indirect dispatches. After the condition clears, each remaining pass still costs a few empty dispatches. Bodies can nest conditions and loops. In C++, use `Sequence::appendIf` and `Sequence::appendWhile`.

The `cloth` sample drops a mass–spring sheet onto a walking, skinned Blender character. Tensor programs predict the positions and compute the normals. A compute shader resolves contact with signed distance fields attached to the bones. SceneGraph reads the updated vertex buffers directly. The CPU selects candidate fields using a bounding volume hierarchy.

Build with `cmake --build build --target cloth`, then run `./cloth` from `build/samples` so it can find both `basic-male-cc.blend` and `basic-male-collision.sdf`. The [Python lesson](https://dkturner.github.io/hotfish/tutorial/#cloth) walks through the same simulation.

The C++ `cloth_belt` sample and [its Python counterpart](samples/cloth_belt.py) drape a poncho over the same character. Two quadratic B-spline panels meet over the shoulders and down the sides below the armholes. The panels rest on the shoulders and flare around both thighs. A pre-threaded elastic rope tightens around the waist under its own tension. Contact and friction support the whole outfit from the first step, with no pins or animated grips. After 1.10 seconds of settling the character accelerates to 1.4 m/s. The camera tracks forward travel while the hips sway, rise and turn with each stride. Each sweep combines elastic forces, contact with the Cosserat strand and the moving character, and the inertia of each fabric control. Drag with the middle mouse button to orbit.

```sh
cmake --build build --target cloth_belt
./build/samples/cloth_belt
./build/samples/cloth_belt --check --frames 180
```

Run either version with `--headless` to report end separation, mean belt height, shoulder and waist clearance, cloth–rope contacts and contacts between the two loops of the knot. Use `--check` to test the fit at the final walking frame. Both versions use six simulation steps per frame when a frame count is specified. Run `python samples/benchmark_poncho.py` with NumPy to compare the control, collision and render grids. The [physics guide](doc/python/physics.rst) describes the material, solver and accuracy measurements.

### Drive mesh attributes from tensors

After adding the mesh to a render graph builder, bind a packed tensor view before calling `builder.create()`. The tensor's dtype and shape must match the attribute and its shader input. For positions, use `float32` with shape `(vertex_count, 3)`.

```python
builder.bind_vertex_buffer(mesh, "position", positions.view)
```

Write the tensor in the frame before drawing. The renderer reads the same GPU allocation.

### Drive a SceneGraph rig

The glTF loader imports joint hierarchies, inverse bind matrices, and vertex influences. The Blender loader imports armatures and per-vertex skin weights. In Python, use `graph.rig_count(drawable_id)` to count the skin instances on a drawable and `graph.rig(drawable_id, index)` to retrieve one. Read or change a named joint with `joint_pose` and `set_joint_pose`, then call `rig.record(frame)` before the first draw. The C++ `Rig` resolves joint names through `jointIndex`.

To drive the pose on the GPU, call `rig.record(frame, pose=pose_tensor.view)` with a packed `float32` view of shape `(len(rig.joint_names), 10)`. Each row holds a local translation, a quaternion in x, y, z, w order, and local scale. Use `rig.pose_view(frame)` to write directly into the rig's pose storage for the current frame. Write the complete pose before recording skinning.

```python
pose = rig.pose_view(frame)
pose_program.record(frame, pose_inputs, [pose])
rig.record(frame, pose=pose)
drawable.draw(frame)
```

`joint_transforms` gives the posed joint matrices in asset scene coordinates. `deformed_vertices` gives the skinned positions, normals, or tangents in mesh coordinates. Both return frame-local buffer regions for other GPU work such as collision detection.

### Share storage with PyTorch and TensorFlow

Create a Hotfish tensor with `host_visible=True` for zero-copy interchange using host-coherent memory, or use `cuda_shared=True` for a CUDA device pointer with a CUDA-enabled Linux build. The Linux distribution wheels include the CUDA runtime. GPU sharing requires a compatible NVIDIA driver, with Vulkan and CUDA selecting the same NVIDIA GPU and supporting external memory and semaphore file descriptors.

```python
import torch

with positions.external_access() as shared:
    torch_positions = torch.from_dlpack(shared)
    torch_positions.add_(1)

step.run(device)

with positions.external_access():
    print(torch_positions.tolist())
```

The equivalent TensorFlow import uses an eager tensor and a DLPack capsule.

```python
import tensorflow as tf

with positions.external_access() as shared:
    tf_positions = tf.experimental.dlpack.from_dlpack(shared.__dlpack__())
    print(tf.reduce_sum(tf_positions).numpy())
```

Use framework aliases only while the allocation has an active `external_access()` context. Framework aliases keep the allocation alive. A PyTorch alias can be used again in later contexts. Create a fresh TensorFlow alias in each context because TensorFlow treats eager tensors as immutable and may reuse an earlier host readback.

Leave the context before binding the shared tensor to a Hotfish dispatch or frame. Finish recording any open frame before a handoff, and serialize Hotfish calls on the device. The default CUDA handoff waits for outstanding work on either side, including work on framework-created streams. Complete asynchronous CPU work before leaving a host-memory context. The shared allocation is created by Hotfish. To give Hotfish access to PyTorch's own tensors without copies, allocate them from a Hotfish memory pool, as described below.

When all access to a shared tensor happens on one CUDA stream, pass that stream's handle to enqueue the handoffs without blocking for GPU completion. Import and use the alias on that same stream. Hotfish orders later render and compute work after the CUDA work enqueued inside the scope.

```python
stream = torch.cuda.Stream(device=f"cuda:{device.cuda_sharing.device_index}")
with torch.cuda.stream(stream), positions.external_access(stream=stream.cuda_stream) as shared:
    torch_positions = torch.from_dlpack(shared)
    torch_positions.add_(1)
```

### Use PyTorch allocations directly

`tensor.cuda_memory_pool()` returns a `torch.cuda.MemPool` backed by CUDA virtual memory that Vulkan can import. Tensors allocated in that pool can be bound to Hotfish programs in place with `tensor.from_torch(device, tensor)`.

```python
import torch

gpu = torch.device("cuda", device.cuda_sharing.device_index)
producer = torch.cuda.Stream(device=gpu)
consumer = torch.cuda.Stream(device=gpu)
pool = tensor.cuda_memory_pool()
with torch.cuda.stream(producer), torch.cuda.use_mem_pool(pool, device=gpu):
    positions = torch.empty((1024, 3), device=gpu)
    forces = torch.empty_like(positions)

inputs = tensor.from_torch(device, positions)
outputs = tensor.from_torch(device, forces)
with torch.cuda.stream(producer), inputs.external_access(stream=producer.cuda_stream):
    positions.uniform_()

program.submit(device, [inputs], [outputs])

with torch.cuda.stream(consumer), outputs.external_access(stream=consumer.cuda_stream):
    magnitudes = forces.norm(dim=1)
```

The view uses the tensor's shape and strides and keeps the tensor alive. Transposed and other non-negative strided views work. Supported dtypes are uint8, int32, uint32, float16, bfloat16, and float32. Its storage offset must meet the device's storage-buffer alignment, which tensors allocated directly from the pool satisfy.

Use the same imported view for the handoffs and Vulkan bindings. Entering the scope queues a wait for earlier Vulkan work on the specified CUDA stream. Leaving it makes later Vulkan work wait for that stream. Keep the view and its tensor alive through their last asynchronous use, and order any other streams touching the same bytes. Callers that already synchronize explicitly can continue to use the view directly. Tensors from PyTorch's default allocator raise a `ValueError`. This needs a CUDA-enabled Linux build and a PyTorch version with `torch.cuda.MemPool`. In C++, `tensor::allocateCudaMemory` and `tensor::importCudaBuffer` provide the same import. `hotfish_cuda_malloc` and `hotfish_cuda_free` are the pluggable-allocator entry points.

The optional framework tests run with `python tests/tensor_interop.py torch` or `python tests/tensor_interop.py tensorflow`. Add `--cuda` with a CUDA-enabled build on compatible hardware. [PyTorch DLPack](https://docs.pytorch.org/docs/stable/dlpack.html) · [TensorFlow DLPack](https://www.tensorflow.org/api_docs/python/tf/experimental/dlpack/from_dlpack)

[canvas-css]: https://github.com/dkturner/hotfish/blob/main/doc/canvas-css.md
