# Neural field showcase

Train a coordinate MLP on a scalar function of `x`, `y`, and `z` in the cube `[-1, 1]³`. Two views show the same slice of the network prediction and its signed residual, which is the prediction minus the analytic target. Both views use fixed color scales so changes remain comparable as training progresses.

## Run it

Use Linux, a compatible NVIDIA Vulkan driver, [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/), and a Hotfish build with CUDA interop and the Canvas `<plot>` element. Install PyTorch and Hotfish in the same Python environment. Run the sample from this directory.

```sh
python neural_field.py
```

For a source checkout, run the commands below from the repository root in the Python environment you want to use. CMake keeps the CUDA setting from earlier configurations of `build/`, so set it explicitly when reusing that directory.

```sh
cmake -S . -B build -DHOTFISH_ENABLE_CUDA=ON \
  -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build --target _hotfish
PYTHONPATH=build/python python samples/neural_field/neural_field.py
```

Vulkan and CUDA have to select the same physical GPU. On a hybrid system, list adapters with `direct.Device.adapters()` and pass the NVIDIA adapter UUID as `--adapter UUID`.

## Controls

- Edit the learning rate, batch size, or steps per frame and click **Apply**. The current run keeps its weights and optimizer state.
- Click **Pause** to inspect the current fit. Click the plane button to cycle through X, Y, and Z and use **-** and **+** to move the slice through the cube.
- Click **Start new run** to train from the same initial weights with the settings in the form. The plot overlays held-out mean squared error on a log10 scale for the three most recent runs. A run is marked **tuned** if you changed its learning rate or batch size partway through.

PyTorch generates training points, trains the network, and evaluates the slice on CUDA. It writes the prediction and residual directly into two channels of a Hotfish allocation via a DLPack alias. Two allocations alternate between frames, with semaphore handoffs on PyTorch's CUDA stream. A Vulkan fragment shader samples both channels. Only the scalar validation loss is read back for the UI.

Use `python neural_field.py --check --validation` to check convergence and both shared channels without opening a window. Use `python neural_field.py --frames 120 --validation` for a bounded rendering run.

## Measure frame and handoff time

```sh
python neural_field.py --frames 360 --profile
python neural_field.py --frames 360 --profile --headless
python neural_field.py --frames 360 --profile --headless --blocking-handoff
```

The profiler reports host-side median and p95 times after 30 warm-up frames. Handoff time is the sum of entering and exiting the external access scope. Windowed frame times include presentation. Headless runs draw the scene and Canvas into an image of the same size. `--blocking-handoff` uses one shared allocation and the blocking scope for comparison.
