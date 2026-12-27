# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Measure headless OGC recording and frame completion for the 40×40 fold at 60 Hz."""

from array import array
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from hotfish import direct, tensor

sys.path.append(str(Path(__file__).resolve().parents[1] / "doc/tutorial/examples"))
from cloth_ogc import Cloth, make_fold, make_grid


def snapshot(device, cloth):
    source = tensor.input("source", cloth.positions.view.shape)
    copy = tensor.compile(device, [source], [source])
    host = tensor.Tensor(device, source.shape, host_visible=True)
    state = []
    for item in (cloth.positions, cloth.velocities):
        frame = device.draw_context()
        copy.record(frame, [item.view], [host.view])
        frame.submit().wait()
        state.append((item.view.buffer, host.view.buffer.get_data()))
    return state


def measure(device, cloth, label, cold):
    state = snapshot(device, cloth)
    recording, completion = [], []
    for trial in range(25):
        for buffer, data in state:
            buffer.set_data(0, data)
        if cold:
            cloth.contact.cache.set_data(0, array("I", [0, 0]))
        start = perf_counter()
        frame = device.draw_context()
        cloth.record(frame, [None] * 4, floor_only=True)
        recorded = perf_counter()
        frame.submit().wait()
        finished = perf_counter()
        if trial >= 5:
            recording.append(1000 * (recorded - start))
            completion.append(1000 * (finished - start))
    for buffer, data in state:
        buffer.set_data(0, data)
    print(f"{label}, median recording {median(recording):.2f} ms, including completion {median(completion):.2f} ms",
          flush=True)


if __name__ == "__main__":
    device = direct.Device(graphics=True)
    print(device.adapter.name, flush=True)
    rest, _, faces = make_grid(40)
    cloth = Cloth(device, rest, *make_fold(rest), faces, 40)
    measure(device, cloth, "Initial fold", cold=True)
    for _ in range(120):
        frame = device.draw_context()
        cloth.record(frame, [None] * 4, floor_only=True)
        frame.submit().wait()
    measure(device, cloth, "After 360 substeps", cold=False)
