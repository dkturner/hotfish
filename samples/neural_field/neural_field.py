# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Train a 3D neural scalar field in CUDA and inspect it live in Hotfish."""

import argparse
from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from struct import Struct, unpack
import sys

import torch
from torch import nn
from torch.nn.functional import mse_loss

from hotfish import canvas, direct, tensor


HERE = Path(__file__).resolve().parent
RESOLUTION = 65
SHAPE = (2, RESOLUTION, RESOLUTION)
CANVAS_SIZE = (1280, 800)
VIEW_CONSTANTS = Struct("=4f4i")


def target_field(points):
    """Sample an analytic function of x, y and z over the cube [-1, 1]^3."""
    x, y, z = points.unbind(dim=-1)
    wave = torch.sin(math.pi * (x + 0.4 * z)) * torch.cos(math.pi * (y - 0.25 * z))
    ridge = torch.sin(2 * math.pi * (z + 0.2 * x - 0.15 * y))
    bump = torch.exp(-6 * ((x - 0.35).square() + (y + 0.3).square() + (z - 0.25).square()))
    hollow = torch.exp(-5 * ((x + 0.4).square() + (y - 0.35).square() + (z + 0.3).square()))
    return 0.5 * wave + 0.18 * ridge + 0.32 * (bump - hollow)


class FieldNetwork(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(9, 64, device=device), nn.SiLU(),
                                    nn.Linear(64, 64, device=device), nn.SiLU(),
                                    nn.Linear(64, 64, device=device), nn.SiLU())
        self.output = nn.Linear(64, 1, device=device)

    def features(self, points):
        angles = math.pi * points
        return self.hidden(torch.cat((points, angles.sin(), angles.cos()), dim=-1))

    def forward(self, points):
        return self.output(self.features(points)).squeeze(-1)

    @torch.no_grad()
    def predict_into(self, points, destination):
        # The final affine layer writes straight into the DLPack alias.
        torch.addmm(self.output.bias, self.features(points), self.output.weight.T,
                    out=destination.view(-1, 1))


class FieldSlices:
    def __init__(self, storage):
        self.storage = storage
        with storage.external_access() as shared:
            self.samples = torch.from_dlpack(shared)
        self.device = self.samples.device
        unit = torch.linspace(-1, 1, RESOLUTION, device=self.device)
        v, u = torch.meshgrid(unit, unit, indexing="ij")
        self.u, self.v = u.flatten(), v.flatten()
        self.view = None

    @torch.no_grad()
    def publish(self, model, axis, coordinate):
        if self.view != (axis, coordinate):
            components = [self.u, self.v]
            components.insert(axis, torch.full_like(self.u, coordinate))
            self.points = torch.stack(components, dim=-1)
            self.target = target_field(self.points).view(RESOLUTION, RESOLUTION)
            self.view = axis, coordinate
        # The context completes the CUDA writes before Vulkan samples either channel.
        with self.storage.external_access():
            model.predict_into(self.points, self.samples[0])
            torch.sub(self.samples[0], self.target, out=self.samples[1])


@dataclass(frozen=True)
class Settings:
    learning_rate: float = 0.003
    batch_size: int = 1024
    steps_per_frame: int = 4

    def __post_init__(self):
        if not 0.00001 <= self.learning_rate <= 0.1:
            raise ValueError("Use a learning rate from 0.00001 to 0.1.")
        if not 32 <= self.batch_size <= 8192:
            raise ValueError("Use a batch size from 32 to 8192.")
        if not 1 <= self.steps_per_frame <= 32:
            raise ValueError("Use 1 to 32 steps per frame.")


@dataclass
class Run:
    number: int
    settings: Settings
    history: list[tuple[int, float]] = field(default_factory=list)
    tuned: bool = False

    def record(self, step, loss):
        if len(self.history) >= 192:
            self.history[1:-1] = self.history[2:-1:2]
        self.history.append((step, loss))

    @property
    def legend(self):
        name = f"Run {self.number}  ·  LR {self.settings.learning_rate:g}  ·  Batch {self.settings.batch_size}"
        return name + "  ·  tuned" if self.tuned else name


class Training:
    def __init__(self, device, settings):
        self.device = device
        self.runs = deque(maxlen=3)
        self.generator = torch.Generator(device=device)
        holdout = torch.Generator(device=device).manual_seed(43)
        self.validation_points = self.points(4096, holdout)
        self.validation_targets = target_field(self.validation_points)
        self.restart(settings)

    def points(self, count, generator):
        return torch.rand((count, 3), device=self.device, generator=generator).mul_(2).sub_(1)

    def restart(self, settings):
        # Start each run from the same weights and use the same random stream.
        torch.manual_seed(42)
        self.generator.manual_seed(42)
        self.model = FieldNetwork(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=settings.learning_rate,
                                          fused=self.device.type == "cuda")
        self.settings = settings
        self.step = 0
        self.runs.append(Run(self.runs[-1].number + 1 if self.runs else 1, settings))
        self.measure()

    def apply(self, settings):
        previous = self.settings
        self.settings = settings
        for group in self.optimizer.param_groups:
            group["lr"] = settings.learning_rate
        if (previous.learning_rate, previous.batch_size) != (settings.learning_rate, settings.batch_size):
            self.runs[-1].tuned = True

    def advance(self, steps):
        for _ in range(steps):
            points = self.points(self.settings.batch_size, self.generator)
            self.optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(self.model(points), target_field(points))
            loss.backward()
            self.optimizer.step()
        self.step += steps

    @torch.no_grad()
    def measure(self):
        run = self.runs[-1]
        if run.history and run.history[-1][0] == self.step:
            return
        # Read back one scalar for Canvas. The field and residual stay on the device.
        loss = mse_loss(self.model(self.validation_points), self.validation_targets).item()
        run.record(self.step, loss)


class Panel:
    def __init__(self, training, slices):
        self.training, self.slices = training, slices
        self.paused = False
        self.axis = 2
        self.slice_index = 0
        self.pending = None
        settings = training.settings
        self.values = canvas.PropertyBag(learning_rate=str(settings.learning_rate), batch=str(settings.batch_size),
                                         steps=str(settings.steps_per_frame), message="", pause="Pause")
        self.values.set_event_handler("apply", self.apply)
        self.values.set_event_handler("restart", lambda: self.apply(restart=True))
        self.values.set_event_handler("toggle_pause", self.toggle_pause)
        self.values.set_event_handler("cycle_axis", self.cycle_axis)
        self.values.set_event_handler("slice_down", lambda: self.move_slice(-1))
        self.values.set_event_handler("slice_up", lambda: self.move_slice(1))
        self.update_chart()

    def apply(self, restart=False):
        try:
            rate = float(self.values["learning_rate"])
            batch = int(self.values["batch"])
            steps = int(self.values["steps"])
        except ValueError:
            self.values["message"] = "Enter a rate and two whole numbers."
            return
        try:
            self.pending = Settings(rate, batch, steps), restart
        except ValueError as error:
            self.values["message"] = str(error)
            return
        self.values["message"] = ""

    def toggle_pause(self):
        self.paused = not self.paused
        self.values["pause"] = "Resume" if self.paused else "Pause"

    def cycle_axis(self):
        self.axis = (self.axis + 1) % 3

    def move_slice(self, amount):
        self.slice_index = max(-10, min(10, self.slice_index + amount))

    def update_chart(self):
        records = []
        previous = list(reversed(self.training.runs))
        for index, run in enumerate(previous):
            channel = f"run{index}"
            records.extend({"step": step, channel: math.log10(max(loss, 1e-12))}
                           for step, loss in run.history if math.isfinite(loss))
        self.values["history"] = records
        for index in range(3):
            self.values[f"legend{index}"] = previous[index].legend if index < len(previous) else ""
            self.values[f"show{index}"] = index < len(previous)

    def tick(self):
        training = self.training
        changed = False
        if self.pending:
            settings, restart = self.pending
            self.pending = None
            if restart:
                training.measure()
                training.restart(settings)
                changed = True
            else:
                training.apply(settings)
            self.update_chart()

        if not self.paused:
            training.advance(training.settings.steps_per_frame)
            changed = True
        run = training.runs[-1]
        if training.step - run.history[-1][0] >= 16:
            training.measure()
            self.update_chart()

        coordinate = self.slice_index / 10
        if changed or self.slices.view != (self.axis, coordinate):
            self.slices.publish(training.model, self.axis, coordinate)
        state = "Paused" if self.paused else "Training"
        self.values["state"] = f"{state}  ·  run {run.number}  ·  step {training.step:,}"
        self.values["loss"] = f"{run.history[-1][1]:.3e}"
        self.values["axis"] = f"{'XYZ'[self.axis]} plane"
        self.values["slice"] = f"{'XYZ'[self.axis]} = {coordinate:+.1f}"


class FieldRenderer:
    def __init__(self, resources, subpass, slices):
        self.slices = slices
        descriptors = resources.add_descriptor_set()
        view = slices.storage.view
        descriptors.add_data(view.buffer, view.byte_size, view.offset)
        self.descriptors = descriptors.create()
        vertex = direct.Shader.compile((HERE / "field.vert").read_text(encoding="utf-8"), direct.ShaderType.VERTEX)
        fragment = direct.Shader.compile((HERE / "field.frag").read_text(encoding="utf-8"), direct.ShaderType.FRAGMENT)
        self.surface = self.make_pipeline(resources, subpass, vertex, fragment, direct.PrimitiveTopology.TRIANGLE_LIST)
        self.bounds = self.make_pipeline(resources, subpass, vertex, fragment, direct.PrimitiveTopology.LINE_LIST)

    def make_pipeline(self, resources, subpass, vertex, fragment, topology):
        builder = resources.add_pipeline()
        builder.vertex_shader(vertex)
        builder.fragment_shader(fragment)
        builder.backface_cull(False)
        builder.depth_test(True)
        builder.topology(topology)
        builder.add_descriptor_set(self.descriptors)
        builder.add_push_constants(VIEW_CONSTANTS.size)
        return builder.attach(subpass)

    def draw(self, frame):
        extent = frame.framebuffer_size()
        fit = min(extent.width / CANVAS_SIZE[0], extent.height / CANVAS_SIZE[1])
        scale = (2 * fit / extent.width, 2 * fit / extent.height)
        axis, coordinate = self.slices.view
        for wireframe, pipeline, vertices in ((0, self.surface, 6), (1, self.bounds, 24)):
            frame.pipeline(pipeline)
            frame.descriptor_set(0, self.descriptors)
            for channel, center in enumerate((580, 1018)):
                frame.push_constants(VIEW_CONSTANTS.pack(*scale, center, coordinate, axis, channel, RESOLUTION, wireframe))
                frame.draw_vertices(vertices)


def run_window(window, slices, frames=None):
    training = Training(slices.device, Settings())
    panel = Panel(training, slices)
    render_pass = window.add_render_pass()
    scene, layer, destination = (render_pass.add_subpass() for _ in range(3))
    scene.clear_color((0.004, 0.008, 0.014, 1))
    fields = FieldRenderer(window, scene, slices)
    document = canvas.Canvas.load(HERE / "panel.xml")
    ui = canvas.CanvasRenderer(document, window, scene, layer, destination)
    shown = 0
    while not window.should_close() and (frames is None or shown < frames):
        window.poll_events()
        panel.tick()
        with direct.DrawScope(window) as frame:
            ui.update(frame, panel.values)
            frame.render_pass(render_pass)
            fields.draw(frame)
            ui.draw(frame)
        shown += 1


def check_training(device, slices):
    training = Training(slices.device, Settings())
    initial = training.runs[-1].history[-1][1]
    training.advance(160)
    training.measure()
    final = training.runs[-1].history[-1][1]
    if not 0 <= final < initial:
        raise RuntimeError(f"Validation loss did not improve ({initial:g} to {final:g})")

    slices.publish(training.model, 1, -0.3)
    with slices.storage.external_access() as shared, torch.no_grad():
        alias = torch.from_dlpack(shared)
        if alias.data_ptr() != slices.samples.data_ptr():
            raise RuntimeError("DLPack did not expose the same field storage")
        prediction = training.model(slices.points).view(RESOLUTION, RESOLUTION)
        torch.testing.assert_close(alias[0], prediction)
        torch.testing.assert_close(alias[1], prediction - slices.target)
        expected = alias.square().mean(dim=(1, 2)).tolist()

    field_values = tensor.input("field", SHAPE)
    mean_square = tensor.sum(tensor.sum(field_values * field_values, axis=2), axis=1) / (RESOLUTION ** 2)
    stats = tensor.Tensor(device, (2,), host_visible=True)
    tensor.compile(device, [field_values], [mean_square]).run(device, [slices.storage.view], [stats.view])
    actual = unpack("=2f", stats.view.buffer.get_data())
    if any(not math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-7) for a, b in zip(actual, expected)):
        raise RuntimeError("Vulkan did not see the predictions and residuals written by PyTorch")
    print(f"Validation MSE {initial:.3e} → {final:.3e}. Vulkan verified both shared tensor channels.")


def allocate_slices(resources):
    try:
        return FieldSlices(tensor.Tensor(resources, SHAPE, cuda_shared=True))
    except RuntimeError as error:
        raise SystemExit(f"CUDA sharing needs a CUDA-enabled Hotfish build and the same NVIDIA GPU in Vulkan and PyTorch.\n{error}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check convergence and shared data without a window")
    parser.add_argument("--frames", type=int, help="Stop after this many rendered frames")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation layers")
    args = parser.parse_args()
    if args.frames is not None and (args.frames < 1 or args.check):
        parser.error("--frames requires a positive count and a window")
    if sys.platform != "linux" or not torch.version.cuda or not torch.cuda.is_available():
        raise SystemExit("This sample requires Linux, an NVIDIA GPU, and CUDA-enabled PyTorch.")

    if args.check:
        device = direct.Device(validation=args.validation)
        check_training(device, allocate_slices(device))
        return

    flags = direct.WindowCreateFlags.ENABLE_VALIDATION if args.validation else direct.WindowCreateFlags.DEFAULT
    window = direct.Window(title="Neural field workshop", width=1280, height=800, flags=flags)
    try:
        run_window(window, allocate_slices(window), args.frames)
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
