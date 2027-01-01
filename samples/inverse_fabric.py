# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Fit warp stiffness to a strip's measured extension under a known load."""

import argparse
from math import isclose
from struct import unpack

import numpy as np
from hotfish import direct, geom, physics, tensor


def fit(device, extension, load):
    # Uniform extension of a 1 m strip, free of transverse stress and gravity.
    strip = geom.BSplineSurface.rectangle(1., .2)
    model = physics.Model(gravity=(0., 0., 0.))
    body = model.add_shell(strip)
    x = np.asarray(strip.control_points, np.float32)
    displacement = tensor.parameter("extension")
    k = tensor.parameter("warp")
    direction = x * np.array([1., 0., 0.], np.float32)
    deformed = tensor.constant(x) + displacement * tensor.constant(direction)
    strain = model.fabric_strain(body, deformed)
    # The derivative of strain energy with respect to grip displacement is
    # the tensile force. The derivative of that force gives the fit update.
    energy = .5 * k * tensor.sum(strain.area * strain.warp * strain.warp, axis=0)
    force = tensor.grad(energy, displacement)
    slope, = tensor.vjp([force], [k], [tensor.Expr(1.)])
    program = tensor.compile(device, [displacement, k], [force, slope])
    out = [tensor.Tensor(device, (), host_visible=True) for _ in range(2)]
    guess = 200.
    program.run(device, [extension, guess], [a.view for a in out])
    predicted, derivative = [unpack("=f", a.view.buffer.get_data(0, 4))[0] for a in out]
    if derivative <= 0:
        raise ValueError("the extension is too small to identify warp stiffness")
    return guess + (load - predicted) / derivative


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=float, default=.1, help="Grip displacement in metres")
    parser.add_argument("--load", type=float, default=27.72, help="Force in newtons")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    args = parser.parse_args()
    if args.extension <= 0 or args.load <= 0:
        parser.error("expected a positive tensile load and grip displacement")
    k = fit(direct.Device(adapter=args.adapter, validation=args.validation), args.extension, args.load)
    print(f"Fitted warp stiffness {k:.2f} N/m")
    stretch = 1 + args.extension
    if not isclose(.2 * k * stretch * .5 * (stretch**2 - 1), args.load, rel_tol=.0001):
        raise ArithmeticError("fitted stiffness disagrees with the uniaxial solution")
