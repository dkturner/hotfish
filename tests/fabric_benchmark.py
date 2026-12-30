# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Compare spline control trajectories and warm step times across builds on the same device."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from hotfish import direct, geom, physics


def run(device, degree, spans, frames):
    panel = geom.BSplineSurface.rectangle(1., .7, (spans, spans), degree=degree)
    model = physics.Model()
    body = model.add_shell(panel, physics.FabricMaterial(grain_angle=.3, coupling=20))
    model.pin_surface(body, weight=lambda u, v: max(0., 1.-5.*v))
    start = perf_counter()
    world = model.compile(device, physics.AVBD(iterations=4))
    world.step(1/60, 3)
    view = world.positions(body)
    def read():
        return np.frombuffer(view.buffer.get_data(view.offset, view.byte_size), np.float32)
    read()
    cold = perf_counter()-start
    times, path = [], []
    for _ in range(frames):
        start = perf_counter()
        world.step(1/60, 3)
        path.append(read())
        times.append(perf_counter()-start)
    path = np.stack(path)
    if not np.isfinite(path).all():
        raise ArithmeticError("nonfinite solution")
    print(f"degree {degree}, {spans}x{spans} spans, cold {cold*1e3:.1f} ms, median {median(times)*1e3:.3f} ms/frame")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--save")
    parser.add_argument("--compare")
    args = parser.parse_args()
    device = direct.Device(adapter=args.adapter)
    paths = {f"d{d}_s{s}": run(device, d, s, args.frames) for d, s in [(2, 4), (3, 4), (3, 10)]}
    if args.save:
        np.savez(args.save, **paths)
    if args.compare:
        with np.load(args.compare) as ref:
            for name, path in paths.items():
                print(name, "maximum difference (m)", np.max(np.abs(path-ref[name])))
                np.testing.assert_allclose(path, ref[name], atol=2e-5, rtol=0)

