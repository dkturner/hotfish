# hotfish

## Python bindings

- `hotfish.direct` exposes windows, render passes, subpasses, pipelines, buffers, and frame recording.
- `hotfish.pyscene` loads and builds scene graphs and compiles them into render graphs.
- `hotfish.canvas` loads XML/CSS or builds a Canvas in Python. Its renderer accepts a live dictionary or `PropertyBag` and uses the built-in Open Sans atlas by default.

Build the `_hotfish` target with `HOTFISH_BUILD_PYTHON` enabled. CMake stages an importable package in the build directory's `python` subdirectory. Use `Python3_EXECUTABLE` to select the interpreter that will import the extension.

From the repository root, run the Python teapot demo with PyGLM installed in that interpreter.

```bash
PYTHONPATH=build/python python samples/teapot.py --canvas
```
