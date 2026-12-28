# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Infer bending rigidity from a cantilever's deflection under gravity.

Run with --implicit to use the converged fixed-point derivative. The default
differentiates the finite sequence of colored position and frame sweeps.
"""

import argparse
from array import array
from math import exp, isclose

from hotfish import direct, physics, tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implicit", action="store_true")
    args = parser.parse_args()
    device = direct.Device(graphics=True)
    points = [(i * .1, 0, 0) for i in range(4)]
    rods = physics.Rods(device, points, stretch=3., density=.5, pinned=[0], fixed_frames=[0])
    dt = .06
    shape = (len(points), 3)
    target = tensor.Tensor(device, shape)
    target.view.buffer.set_data(0, array("f", (u for x, y, z in points for u in (x, y, z-9.81*dt*dt))))
    tip = tensor.Tensor(device, (), host_visible=True)
    seed = tensor.Tensor(device, (), host_visible=True)
    seed.view.buffer.set_data(0, array("f", [1]))
    gradient = tensor.Tensor(device, (2,), host_visible=True)

    graph = tensor.StreamGraph(device)
    state = [rods.positions, rods.orientations]
    params = [target, rods.material, rods.rest_orientations]
    loop = graph.fixed_point(state, params, iterations=64) if args.implicit else graph.repeat(12)
    with loop as step:
        step.stage(rods.position_sweep(target, dt))
        step.stage(rods.orientation_sweep(refinements=2))
    graph.output(graph.input(rods.positions)[len(points)-1, 2], tip)
    forward = graph.compile()
    inverse = graph.compile_vjp([tip], [rods.material], [seed], [gradient], checkpoint_interval=4)

    def predict(bend, program=forward):
        rods.set_pose(points)
        rods.bend = bend
        program.run(device)
        return memoryview(tip.view.buffer.get_data()).cast("f")[0]

    # Synthetic measurement. Replace this value with an observed tip height.
    observed = predict(.03)
    bend = .01
    for iteration in range(8):
        z = predict(bend, inverse)
        dz = memoryview(gradient.view.buffer.get_data()).cast("f")[1]
        if not iteration:
            fd = (predict(bend+.0001) - predict(bend-.0001)) / .0002
            print(f"dz/dEI = {dz:.6f}  (finite difference {fd:.6f})")
            if not isclose(dz, fd, rel_tol=.03, abs_tol=1e-5):
                raise ArithmeticError("tip gradient failed the finite-difference check")
        print(f"EI = {bend:.6f} N m²   tip error = {1000*(z-observed):+.5f} mm")
        if abs(z-observed) < 1e-7:
            break
        # A bounded Newton step in log space keeps stiffness positive.
        bend *= exp(max(-.6, min(.6, (observed-z) / (bend*dz))))
    if not isclose(bend, .03, rel_tol=.01):
        raise ArithmeticError("failed to recover the known bending stiffness")


if __name__ == "__main__":
    main()
