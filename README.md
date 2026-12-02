# hotfish

## Python bindings

- `hotfish.direct` exposes windows, render passes, subpasses, pipelines, buffers, and frame recording.
- `hotfish.pyscene` loads and builds scene graphs and compiles them into render graphs.
- `hotfish.canvas` loads XML/CSS or builds a Canvas in Python. Its renderer accepts a live dictionary or `PropertyBag` and uses the built-in Open Sans atlas by default.
- `hotfish.tensor` compiles symbolic expressions into reusable Vulkan compute programs.

Build the `_hotfish` target with `HOTFISH_BUILD_PYTHON` enabled. CMake stages an importable package in the build directory's `python` subdirectory. Use `Python3_EXECUTABLE` to select the interpreter that will import the extension.

Python docstrings come from Doxygen comments in the public C++ headers. In a binding, use `HF_DOC(hotfish::Type::member)` or supply a parameter list such as `HF_DOC(hotfish::Window::cursorMode, "(CursorMode)")` to select an overload. With Doxygen installed, CMake regenerates the docstrings as part of the Python build, including when `HOTFISH_BUILD_DOC` is off. Run the following command and include the updated generated header when changing mapped comments or bindings. Builds without Doxygen use that header.

```bash
cmake --build build --target update-python-docstrings
```

From the repository root, run the Python teapot demo with PyGLM installed in that interpreter.

```bash
PYTHONPATH=build/python python samples/teapot.py --canvas
```

## Tensor compute

The first milestone supports float32 expressions, broadcasting, strided inputs, and packed outputs of the same shape. A program specializes on input shapes and accepts new buffers, strides, and scalar parameters on each run. Buffer offsets follow the device's storage-buffer alignment. Outputs must have byte ranges disjoint from all other bindings.

```python
from struct import pack, unpack
from hotfish import direct, tensor

device = direct.Device()
x = tensor.input("position", (3,))
dt = tensor.parameter("dt")
next_x = tensor.compile(device, inputs=[x, dt], outputs=[x + 2 * dt])
positions = tensor.Tensor(device, (3,), hostVisible=True)
result = tensor.Tensor(device, (3,), hostVisible=True)
positions.view.buffer.setData(0, pack("=3f", 1, 2, 3))
next_x.run(device, [positions.view, 0.25], [result.view])
print(unpack("=3f", result.view.buffer.getData()))
```

`Program.run` waits for a headless dispatch to finish. `Program.record` records compute before the first render pass and lets Direct synchronize access to the declared buffer ranges. The C++ `rigidbody` sample feeds a custom shader's output into a fused Euler program and binds the new positions as SceneGraph vertex data. Build and run it with `cmake --build build --target rigidbody` and `build/samples/rigidbody`.
