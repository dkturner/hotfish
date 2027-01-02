# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Geometry, symbolic energy and Vulkan regression tests for spline shells."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hotfish import direct, geom, physics, tensor

samples = str(Path(__file__).resolve().parents[1] / "samples")
with patch.object(sys, "path", [samples, *sys.path]):
    import cloth_belt as poncho
    from benchmark_poncho import distances, measure


def read(view):
    return np.frombuffer(view.buffer.get_data(view.offset, view.byte_size), np.float32).reshape(view.shape)


def upload(values):
    data = np.asarray(values, np.float32)
    a = tensor.Tensor(device, data.shape, host_visible=True)
    a.view.buffer.set_data(0, data.tobytes())
    return a


def evaluate(inputs, outputs, values):
    program = tensor.compile(device, inputs, outputs)
    buffers = [tensor.Tensor(device, expr.shape, host_visible=True) for expr in outputs]
    program.run(device, values, [a.view for a in buffers])
    return [read(a.view) for a in buffers]


class Splines(unittest.TestCase):
    def test_refine(self):
        for degree in (2, 3, (2, 3)):
            s = geom.BSplineSurface.rectangle(2, 1, spans=(3, 2), degree=degree)
            cp = np.array(s.control_points)
            cp[:, 2] = np.sin(cp[:, 0] * 2) + cp[:, 1] ** 2
            s = geom.BSplineSurface(cp.reshape(s.shape[1], s.shape[0], 3), s.knots_u, s.knots_v, s.degree)
            uv = [(0., 0.), (.29, .39), (.8, .43), (1., 1.)]
            samples = [s.derivatives(u, v) for u, v in uv]
            s.insert_knot_u(.1)
            s.insert_knot_v(.9)
            s.refine(2, 2)
            for (u, v), before in zip(uv, samples):
                after = s.derivatives(u, v)
                for attr in ("position", "du", "dv", "duu", "duv", "dvv"):
                    np.testing.assert_allclose(getattr(before, attr), getattr(after, attr), atol=.001)
            self.assertEqual(s.tessellate(3, 4).num_vertices, 20)
            with self.assertRaises(ValueError):
                s.evaluate(1.01, 0.)
        with self.assertRaises(ValueError):
            geom.BSplineSurface.rectangle(1, 1, degree=4)

    def test_basis(self):
        s = geom.BSplineSurface.rectangle(1, 2, (2, 3))
        basis = s.basis([(0, 1), (.31, .83), (1, 0)])
        x = np.asarray(s.control_points, np.float32)
        f = np.arange(9, dtype=np.float32).reshape(3, 3)
        for op in (basis, basis.du, basis.dv, basis.duu, basis.duv, basis.dvv):
            self.assertAlmostEqual(float(np.vdot(op.apply(x), f)), float(np.vdot(x, op.transpose_apply(f))), delta=.0001)
        a = tensor.input("x", x.shape)
        b = tensor.input("f", f.shape)
        y, z = evaluate([a, b], [basis.apply(a), basis.transpose_apply(b)], [upload(x).view, upload(f).view])
        np.testing.assert_allclose(y, basis.apply(x), atol=1e-6)
        np.testing.assert_allclose(z, basis.transpose_apply(f), atol=1e-6)

        gpu = basis.apply(upload(x), device=device)
        np.testing.assert_allclose(read(gpu.view), y, atol=1e-6)
        gpu = basis.transpose_apply(upload(f), device=device)
        np.testing.assert_allclose(read(gpu.view), z, atol=1e-6)

    def test_energy(self):
        s = geom.BSplineSurface.rectangle(1, 1)
        m = physics.Model()
        body = m.add_shell(s)
        x = tensor.input("x", [16, 3])
        k = tensor.parameter("warp")
        strain = m.fabric_strain(body, x)
        energy = strain.energy(k, 800, 150, .002)
        grad, forces = tensor.vjp([energy], [k, x], [tensor.Expr(1)])
        positions = np.asarray(s.control_points) * [1.1, 1, 1] + [.2, 0, .3]
        e, g, dx = evaluate([x, k], [energy, grad, forces], [upload(positions).view, 1200.])
        self.assertAlmostEqual(float(dx[3::4, 0].sum()), 1200 * 1.1 * .105, delta=.002)
        np.testing.assert_allclose(dx.sum(axis=0), 0, atol=.0002)
        expected = .5 * (.5 * (1.1**2 - 1))**2
        self.assertAlmostEqual(float(g), expected, places=6)
        self.assertAlmostEqual(float(e), 1200 * expected, places=4)

    def test_element_derivatives(self):
        a, b = tensor.parameter("a"), tensor.parameter("b")
        grad, hess = tensor.element_derivatives(a*a*b + 3*b*b, [a, b])
        x = tensor.input("x", [3])
        values = np.array([-1., 0., 2.], np.float32)
        expressions = tensor.map_elements([a, b], grad+hess, [x, tensor.Expr(2.)])
        actual = evaluate([x], expressions, [upload(values).view])
        expected = [4*values, values**2+12, np.full(3, 4), 2*values, np.full(3, 6)]
        np.testing.assert_allclose(actual, expected)
        with self.assertRaises(ValueError):
            tensor.map_elements([a], [a*b], [x])

    def test_panel_blocks_and_strip_response(self):
        # A unit square pulled to 2% Green strain: first Piola traction
        # is stretch times the second Piola resultant.
        panel = geom.BSplineSurface.rectangle(1, 1, (2, 3), degree=2)
        model = physics.Model()
        material = poncho.wool()
        model.add_shell(panel, material)  # Nonzero offset for the panel under test.
        body = model.add_shell(panel, material)
        masses = model.fabric_masses(body)
        self.assertAlmostEqual(sum(masses), .32, places=6)
        self.assertGreater(max(masses), min(masses))
        points = np.array(panel.control_points, np.float32)
        x = tensor.input("x", points.shape)
        dt = 1/360
        block = model.fabric_blocks(body, x, x, dt)
        for axis, load in enumerate((12., 17.)):
            stretched = points.copy()
            stretched[:, axis] *= np.sqrt(1.04)
            force, hessian = evaluate([x], [block.force, block.hessian], [upload(stretched).view])
            force = force / dt**2
            np.testing.assert_allclose(force.sum(axis=0), 0., atol=.0001)
            self.assertAlmostEqual(float(-force[points[:, axis] == points[:, axis].max(), axis].sum()),
                                   load*np.sqrt(1.04), places=3)
            self.assertTrue(np.all(hessian[:, [0, 3, 5]] >= 0))
        # Rotate the weft direction without changing its length. Only shear
        # contributes, and the top-edge resultant is 2 * 0.1 N/m.
        sheared = points.copy()
        sheared[:, 0] += .1*points[:, 1]
        sheared[:, 1] *= np.sqrt(.99)
        force, = evaluate([x], [block.force], [upload(sheared).view])
        load = -force[points[:, 1] == points[:, 1].max(), 0].sum()/dt**2
        self.assertAlmostEqual(float(load), .2, places=3)
        with self.assertRaises(ValueError):
            model.fabric_blocks(body, x, x, 0)
        with self.assertRaises(ValueError):
            model.fabric_blocks(body, x, x[0], dt)

    def test_objective_damping(self):
        panel = geom.BSplineSurface.rectangle(1, 1, (2, 3), degree=2)
        model = physics.Model()
        body = model.add_shell(panel, poncho.wool())
        rest = np.array(panel.control_points, np.float32) - [.5, .5, 0]
        x, old = [tensor.input(name, rest.shape) for name in ("x", "old")]
        dt = 1/60
        moving = model.fabric_blocks(body, x, old, dt).force
        stationary = model.fabric_blocks(body, x, x, dt).force
        angle = np.deg2rad(5)
        a, b = np.cos(angle), np.sin(angle)
        for curved in (False, True):
            q = rest.copy()
            if curved:
                q[:, 2] = q[:, 0]**2 + .2*q[:, 0]*q[:, 1]
            rotated = q @ np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]])
            rotated = rotated @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])
            f, = evaluate([x, old], [(moving-stationary)/dt**2], [upload(rotated).view, upload(q).view])
            np.testing.assert_allclose(f, 0, atol=1e-4)

    def test_directional_bending_and_damping(self):
        panel = geom.BSplineSurface.rectangle(1, 1, degree=2)
        model = physics.Model()
        material = physics.FabricMaterial(warp_stiffness=0, weft_stiffness=0, shear_stiffness=0,
                    warp_bending_stiffness=.1, weft_bending_stiffness=.4, twist_stiffness=.2,
                    bending_damping=.01)
        body = model.add_shell(panel, material)
        q = np.array(panel.control_points, np.float32)
        x = tensor.input("x", q.shape)
        static = model.fabric_blocks(body, x, x, .005)
        moving = model.fabric_blocks(body, x, tensor.constant(q), .005)
        energy = model.fabric_energy(body, x)
        energies = []
        for axis in (0, 1):
            bent = q.copy()
            bent[:, 2] = .3*(q[:, axis]-.5)**2
            e, a, b = evaluate([x], [energy, static.force, moving.force], [upload(bent).view])
            energies.append(float(e))
            self.assertGreater(np.linalg.norm(a), 1e-8)
            np.testing.assert_allclose(b, 3*a, atol=1e-10)
        self.assertAlmostEqual(energies[1]/energies[0], 4., places=4)
        twisted = q.copy()
        twisted[:, 2] = .2*(q[:, 0]-.5)*(q[:, 1]-.5)
        strain = model.fabric_strain(body, x)
        e, twist = evaluate([x], [energy, tensor.sum(strain.area*strain.kuv**2, 0)], [upload(twisted).view])
        self.assertAlmostEqual(float(e/twist), .2, places=5)

    def test_compression_and_fields(self):
        panel = geom.BSplineSurface.rectangle(1, 1, degree=2)
        model = physics.Model(gravity=(0, 0, 0))
        material = physics.FabricMaterial(warp_stiffness=600, weft_stiffness=800, warp_compression_stiffness=60,
                                         weft_compression_stiffness=160, bending_damping=.002)
        body = model.add_shell(panel, material)
        q = np.array(panel.control_points, np.float32)
        x = tensor.input("x", q.shape)
        for axis, moduli in enumerate(((600, 60), (800, 160))):
            for sign, modulus in zip((1, -1), moduli):
                compressed = q.copy()
                compressed[:, axis] *= np.sqrt(1 + sign*.1)
                e, = evaluate([x], [model.fabric_energy(body, x)], [upload(compressed).view])
                self.assertAlmostEqual(float(e), .5*modulus*.05**2, places=5)
        world = model.compile(device, physics.AVBD(iterations=1, fabric_linear_iterations=3))
        for bad in (dict(warp_compression_stiffness=-1), dict(twist_stiffness=float("nan")),
                    dict(warp_compression_stiffness=0, coupling=1), dict(bending_damping=-.1)):
            with self.assertRaises(ValueError):
                world.set_fabric_material(body, physics.FabricMaterial(**bad))
        other = physics.FabricMaterial(warp_compression_stiffness=0, twist_stiffness=.03,
                                       weft_bending_stiffness=.1, bending_damping=.01)
        materials = [material, other]*(model.fabric_point_count(body)//2)
        world.set_fabric_material(body, materials)
        velocity = q*[-2., -.6, 0.]
        velocity[:, 2] = q[:, 0]*q[:, 1]
        world.set_vertex_velocities(body, velocity)
        world.step(.01)
        fields = np.array([m.coefficients() for m in materials], np.float32)
        state = model.state_inputs()
        coeff = tensor.input("coeff", fields.shape)
        out = model.fabric_step(state, .01, linear_iterations=3, material=coeff)
        result, = evaluate([*state, coeff], [out.deformable_position],
                           [upload(a).view for a in (q[:, None], velocity[:, None], fields)])
        np.testing.assert_allclose(result[:, 0], read(world.positions(body)), atol=2e-6)

    def test_full_tangent_and_solve(self):
        panel = geom.BSplineSurface.rectangle(1, 1, degree=2)
        model = physics.Model()
        body = model.add_shell(panel, poncho.wool())
        # Differentiate the force independently of the mixed-derivative kernel.
        model.set_fabric_energy(body, lambda s, m: s.energy(m), physics.FabricTangent.EXACT)
        rest = np.array(panel.control_points, np.float32)
        q = rest * [1.1, 1.05, 1.]
        q[:, 2] = .1*q[:, 0]*q[:, 1]
        x, d = (tensor.input(name, rest.shape) for name in ("x", "d"))
        old = tensor.constant(rest)
        dt = .008
        force = model.fabric_blocks(body, x, old, dt).force
        product = model.fabric_tangent_product(body, x, old, d, dt)
        direction = np.zeros_like(rest)
        direction[4] = [1, .5, -.3]
        h = .001
        args = [upload(q).view, upload(direction).view]
        action, = evaluate([x, d], [product], args)
        plus, = evaluate([x], [force], [upload(q+h*direction).view])
        minus, = evaluate([x], [force], [upload(q-h*direction).view])
        np.testing.assert_allclose(action, (minus-plus)/(2*h), atol=3e-6, rtol=.003)
        self.assertGreater(np.linalg.norm(action[0]), 1e-5)

        # Dense reference for a tiny panel, including inertia. Only the
        # centre control is loaded. Neighbours must move in the same solve.
        program = tensor.compile(device, [x, d], [product])
        buf = tensor.Tensor(device, rest.shape, host_visible=True)
        cols = []
        for v in np.eye(rest.size):
            program.run(device, [args[0], upload(v.reshape(q.shape)).view], [buf.view])
            cols.append(read(buf.view).flatten())
        K = np.array(cols).T
        np.testing.assert_allclose(K, K.T, atol=1e-7)
        mass = .1
        ext = physics.inertia_block(x, x+d, mass)
        delta = model.fabric_solve(x, old, dt, ext, linear_iterations=6)
        f, actual = evaluate([x, d], [force, delta], args)
        expected = np.linalg.solve(K + mass*np.eye(rest.size), (f + mass*direction).ravel())
        np.testing.assert_allclose(actual.ravel(), expected, atol=2e-6)

        # One step from an accurate estimate must preserve it. A loose
        # tolerance accepts the first cold correction for this near-diagonal system.
        guess = tensor.input("guess", rest.shape)
        warm = model.fabric_solve(x, old, dt, ext, initial=guess, linear_iterations=1)
        adaptive = model.fabric_solve(x, old, dt, ext, relative_tolerance=.9, linear_iterations=4)
        first = model.fabric_solve(x, old, dt, ext, linear_iterations=1)
        warm_q, adaptive_q, first_q = evaluate([x, d, guess], [warm, adaptive, first],
                                              [*args, upload(expected.reshape(rest.shape)).view])
        np.testing.assert_allclose(warm_q.ravel(), expected, atol=2e-6)
        np.testing.assert_array_equal(adaptive_q, first_q)
        self.assertGreater(np.linalg.norm(first_q.ravel()-expected), 1e-5)
        for tolerance in (-.1, 1., float("nan")):
            with self.assertRaises(ValueError):
                model.fabric_solve(x, old, dt, ext, relative_tolerance=tolerance)
        with self.assertRaises(ValueError):
            model.fabric_solve(x, old, dt, ext, initial=guess[0])

    def test_custom_law_and_field(self):
        panel = geom.BSplineSurface.rectangle(1, 1, (1, 1), degree=2)
        model = physics.Model(gravity=(0, 0, 0))
        body = model.add_shell(panel)
        captured = tensor.parameter("undeclared")
        with self.assertRaises(ValueError):
            model.set_fabric_energy(body, lambda s, c: captured*s.warp)
        calls = []

        def density(s, c):
            calls.append(1)
            e = s.warp*s.warp
            return c.warp*(.5*e + 4*e*e)

        model.set_fabric_energy(body, density, physics.FabricTangent.EXACT)
        model.pin_edge(body, "u_min")
        x = tensor.input("x", [9, 3])
        points = np.array(panel.control_points, np.float32)
        energy, = evaluate([x], [model.fabric_energy(body, x)], [upload(points*[1.1, 1, 1]).view])
        self.assertAlmostEqual(float(energy), 1200*(.5*.105**2 + 4*.105**4), places=4)
        world = model.compile(device, physics.AVBD(iterations=2))
        n = model.fabric_point_count(body)
        self.assertEqual(n, 16)
        off = physics.FabricMaterial(warp_stiffness=0)
        on = physics.FabricMaterial()
        with self.assertRaises(ValueError):
            world.set_fabric_material(body, [off, on])
        with self.assertRaises(ValueError):
            world.set_fabric_material(body, physics.FabricMaterial(area_density=.8))

        def extension(field):
            world.set_fabric_material(body, field)
            world.reset()
            world.set_vertex_velocities(body, points*[2, 0, 0])
            world.step(.02)
            return read(world.positions(body))[2::3, 0].mean()

        free = extension(off)
        self.assertAlmostEqual(float(free), 1.04, places=5)
        self.assertLess(extension(on), extension([off, on]*(n//2)))
        self.assertLess(extension([off, on]*(n//2)), free)
        self.assertEqual(len(calls), 1)

    def test_functional_fabric(self):
        panel = geom.BSplineSurface.rectangle(1, .7, (1, 1), degree=2)
        model = physics.Model()
        body = model.add_shell(panel)
        pins = model.pin_edge(body, "u_min")
        world = model.compile(device, physics.AVBD(iterations=1))
        weights = np.array([1., .5, .8], np.float32)
        world.set_constraint_weights(pins, weights)
        points = np.array(panel.control_points, np.float32)
        velocity = points * np.array([2., .1, 1.], np.float32)
        world.set_vertex_velocities(body, velocity)
        dt = .012
        world.step(dt)
        state = model.state_inputs()
        k, w = tensor.input("k", (6,)), tensor.input("w", (3,))
        out = model.fabric_step(state, dt, material=k, weights=w)
        y = out.deformable_position
        loss = tensor.sum(tensor.sum(tensor.sum(y, 2), 1), 0)
        derivatives = tensor.vjp([loss], [*state, k, w], [tensor.Expr(1.)])
        program = tensor.compile(device, [*state, k, w], [y, *derivatives])
        # Guard against inlining the element adjoint into multi-megabyte
        # shaders in the full four-iteration solve.
        self.assertLess(max(map(len, program.shaders)), 1024 * 1024)
        buffers = [tensor.Tensor(device, e.shape, host_visible=True) for e in [y, *derivatives]]
        params = np.array([1200., 800., 150., .002, .002, 0.], np.float32)

        def run(coeff, strength):
            args = [upload(a) for a in [points[:, None], velocity[:, None], coeff, strength]]
            program.run(device, [a.view for a in args], [a.view for a in buffers])
            return [read(a.view).copy() for a in buffers]

        result, dx, dv, dk, dw = run(params, weights)
        np.testing.assert_allclose(result[:, 0], read(world.positions(body)), atol=2e-6)
        self.assertTrue(np.isfinite(dx).all() and np.isfinite(dv).all())
        # Central differences away from the hard pin and contact boundaries.
        for field, i, h, grad in [(points, (-1, 0), .001, dx[:, 0]),
                                  (velocity, (-1, 0), .05, dv[:, 0]),
                                  (params, 0, 20., dk), (weights, 1, .01, dw)]:
            saved = field[i]
            field[i] = saved+h
            plus = run(params, weights)[0]
            field[i] = saved-h
            minus = run(params, weights)[0]
            field[i] = saved
            fd = (plus-minus).sum()/(2*h)
            self.assertGreater(abs(fd), 1.e-7)
            self.assertAlmostEqual(float(grad[i]/fd), 1., delta=.025)


    def test_weighted_field(self):
        for spans in ((1, 1), (2, 2)):
            s = geom.BSplineSurface.rectangle(1, 1, spans)
            m = physics.Model()
            body = m.add_shell(s)
            with self.assertRaises(ValueError):
                m.pin_surface(body, weight=1.01)
            with self.assertRaises(ValueError):
                m.pin_surface(body, weights=[0, 1])
            c = m.pin_surface(body, weight=lambda u, v: v, stiffness=2000, damping=0)
            w = m.compile(device, batch_size=2)
            self.assertEqual(w.position_tensor.view.shape, [2, len(s.control_points), 3])
            w.step(.01)
            xyz = read(w.positions(body, instance=1))
            v = np.array(s.control_points)[:, 1]
            expected = -9.81 * .01**2 * (1 - v)
            np.testing.assert_allclose(xyz[:, 2], expected, atol=1e-7)
            n = len(v)
            target = np.asarray(s.control_points) + [.01, .01, .01]
            w.set_constraint_weights(c, upload(np.ones(n)).view)
            w.set_constraint_targets(c, upload(target).view)
            w.step(.01, substeps=2)
            np.testing.assert_allclose(read(w.positions(body)), target, atol=1e-6)
            w.set_constraint_targets(c, s.control_points)
            w.set_constraint_weights(c, [0.] * n)
            w.step(.005)
            self.assertLess(read(w.positions(body))[0, 2], .01)
            with self.assertRaises(ValueError):
                w.set_constraint_weights(c, [-1] * n)

    def test_image_and_animation(self):
        s = geom.BSplineSurface.rectangle(1, 1)
        m = physics.Model()
        b = m.add_shell(s)
        with tempfile.TemporaryDirectory() as tmp:
            mask = Path(tmp) / "weight.pgm"
            mask.write_bytes(b"P5\n1 2\n255\n\xff\x00")
            m.attach_surface(b, target=s.control_points, weight_map=mask)
        w = m.compile(device)
        surf = w.sample_surface(b, resolution=(8, 5))
        self.assertEqual(len(surf.triangles), 80)
        self.assertEqual(len(surf.texcoords), 54)
        np.testing.assert_allclose(read(surf.positions.view), surf.rest_positions, atol=1e-6)
        np.testing.assert_allclose(read(surf.normals.view), surf.rest_normals, atol=1e-6)
        with direct.DrawScope(device) as frame:
            w.record(frame, .01, substeps=2)
            surf.record(frame)
        device.wait_idle()
        p = read(surf.positions.view)
        self.assertEqual(p[-1, 2], 0.)
        self.assertLess(p[0, 2], -.0005)
        np.testing.assert_allclose(s.basis(surf.texcoords).apply(read(w.positions(b))), p, atol=1e-6)
        n, t = read(surf.normals.view), read(surf.tangents.view)
        np.testing.assert_allclose(np.sum(n*t, axis=1), 0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)

    def test_point_and_legacy_pins(self):
        m = physics.Model()
        b = m.add_shell(geom.BSplineSurface.rectangle(1, 1), physics.ElasticMaterial())
        m.pin_point(b, (.45, .55))
        tri = m.add_shell(geom.TriangleMesh([(0,0,1), (1,0,1), (0,1,1)], [(0,1,2)]))
        m.pin_vertices(tri, [0, 1, 2], weights=[1., .5, 0.])
        w = m.compile(device)
        w.step(.01)
        z = read(w.positions(tri))[:, 2]
        self.assertTrue(z[0] == 1 and z[0] > z[1] > z[2])
        p = m.panel(b).basis([(.45, .55)]).apply(read(w.positions(b)))[0]
        np.testing.assert_allclose(p, [.45, .55, 0], atol=1e-6)

    def test_rigid_feedback(self):
        s = geom.BSplineSurface.rectangle(1, 1)
        m = physics.Model(gravity=(0, 0, 0))
        rigid = m.add_rigid(physics.Sphere(.01), mass=.2, position=(.5, .5, 1))
        b = m.add_shell(s)
        m.attach_point(b, (.5, .5), rigid, (.0, .0, -.95))
        w = m.compile(device, physics.AVBD(multi_workgroup=True))
        w.step(.01, 2)
        center = s.basis([(.5, .5)]).apply(read(w.positions(b)))[0]
        z = read(w.pose(rigid))[2]
        self.assertTrue(.95 < z < 1.)
        self.assertAlmostEqual(center[2], z - .95, places=5)

    def test_material_response(self):
        def stretched(angle):
            s = geom.BSplineSurface.rectangle(1, 1, (2, 1))
            m = physics.Model(gravity=(0, 0, 0))
            b = m.add_shell(s, physics.FabricMaterial(warp_stiffness=500, weft_stiffness=0,
                            shear_stiffness=0, bending_stiffness=0, grain_angle=angle))
            m.pin_edge(b, "u_min")
            w = m.compile(device)
            w.set_vertex_velocities(b, [(x, 0, 0) for x, _, _ in s.control_points])
            w.step(.03, 3)
            return read(w.positions(b))[4, 0]

        self.assertLess(stretched(0), 1.015)
        self.assertAlmostEqual(stretched(np.pi/2), 1.03, places=5)

        def deflection(k):
            s = geom.BSplineSurface.rectangle(1, 1)
            m = physics.Model(gravity=(0, 0, 0))
            b = m.add_shell(s, physics.FabricMaterial(warp_stiffness=0, weft_stiffness=0,
                            shear_stiffness=0, bending_stiffness=k))
            w = m.compile(device)
            w.set_vertex_velocities(b, [(0, 0, 1)] + [(0, 0, 0)]*15)
            w.step(.05)
            return read(w.positions(b))[0, 2]

        self.assertLess(deflection(.03), deflection(0) - .001)

    def test_seam(self):
        for kind in ("stitched", "elastic", "smooth", "creased"):
            m = physics.Model(gravity=(0,0,0))
            a = m.add_shell(geom.BSplineSurface.rectangle(1, 1))
            b = m.add_shell(geom.BSplineSurface.rectangle(1, 1, (1, 2)), pose=physics.Pose((1, 0, .005)))
            m.pin_edge(a, "u_min")
            m.add_seam(a, "u_max", b, "u_min", kind=kind, angle=.1, samples=5)
            w = m.compile(device)
            w.step(.005)
            x, y = (read(w.positions(body)) for body in (a, b))
            self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
            self.assertLess(abs(x[3, 2]-y[0, 2]), .005)
            np.testing.assert_allclose(x[::4], np.array(m.panel(a).control_points)[::4], atol=1e-6)

    def test_batched_creased_seam(self):
        m = physics.Model()
        panel = geom.BSplineSurface.rectangle(1., 1., degree=2)
        a = m.add_shell(panel)
        b = m.add_shell(panel, pose=physics.Pose((1., 0., .01)))
        m.pin_surface(a, weight=lambda u, v: (1-u)**2)
        m.add_seam(a, "u_max", b, "u_min", kind="creased", samples=3, angle=.15)
        world = m.compile(device, physics.AVBD(iterations=2), batch_size=2)
        world.step(.01)
        expected = np.stack([np.concatenate([read(world.positions(body, i)) for body in (a, b)])
                             for i in range(2)], axis=1)
        step = m.fabric_step(m.initial_state(2), .01, iterations=2)
        actual, = evaluate([], [step.deformable_position], [])
        np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_grouped_motion_bound(self):
        # A tight bound on the middle row scales the entire seam triple.
        x = tensor.input("x", (4, 3))
        d = tensor.input("d", (4,))
        groups = tensor.constant(np.array([1, 1, 1, 3], np.uint32))
        goal = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [1, 0, 0]], np.float32)
        bounded = physics.bound_displacement(0*x, x, d, groups=groups, margin=0., fraction=.4)
        result, = evaluate([x, d], [bounded], [upload(goal).view, upload([100, 1, 100, 100]).view])
        np.testing.assert_allclose(result[:, 0], [.2, .4, .6, 1.], atol=1e-6)

    def test_poncho_step(self):
        outfit = poncho.Outfit(device)
        renderer, walk, update, nodes = poncho.scene_graph(device, outfit, device.allocate_image(64, 64))
        fields = outfit.body.collection.fields
        # A true signed distance changes by at most the spacing along an edge.
        for field in fields:
            grid = field.grid
            for axis in range(3):
                self.assertLessEqual(abs(np.diff(np.asarray(grid), axis=axis)).max(), grid.voxel_size+1e-5)
        sample = walk.fixed_step_sampler(poncho.DT)
        # The acceleration phase runs once. Only the steady walk can wrap.
        ramp = round(walk.RAMP/poncho.DT)
        period = round(walk.PERIOD/poncho.DT)
        hip = walk.names.index("Hips")
        self.assertIs(sample(ramp), sample(ramp+period))
        for tick in (ramp//2, period+ramp//2, period+ramp):
            np.testing.assert_allclose(np.asarray(sample(tick)[hip]),
                                       np.asarray(walk.sample(tick*poncho.DT)[hip]), atol=1e-6)
        path = [np.asarray(sample(ramp+i)[hip])[3, :3] for i in range(0, period, 9)]
        self.assertTrue(np.all(np.ptp(path, axis=0) > [.085, .020, .033]))
        self.assertAlmostEqual(walk.SPEED*(walk.gait_time(2)-walk.gait_time(1)), 1.4)
        step = round(poncho.WALK_START/poncho.DT)
        frame = device.draw_context()
        outfit.advance(frame, sample, step, 2)
        frame.submit().wait()
        graph = tensor.StreamGraph(device)
        host = tensor.Tensor(device, outfit.control_x.view.shape, host_visible=True)
        graph.output(graph.input(outfit.control_x), host)
        graph.compile().run(device)
        q = read(host.view)
        self.assertEqual(len(outfit.seams), 10)
        for a, b, c in outfit.seams:
            np.testing.assert_allclose(q[a]+q[c], 2*q[b], atol=1e-6)
        # Render two tessellations from exactly the same state. Their common
        # parameter samples agree and neither writes to the control buffer.
        mapping = poncho.upload(device, (len(outfit.mapping),), outfit.mapping, "I")
        _, _, fine, _, shade = poncho.sample_panels(device, outfit.panels, outfit.control_x, mapping, (90, 144))
        graph = tensor.StreamGraph(device)
        graph.stage(outfit.shade)
        graph.stage(shade)
        views = []
        for src in (outfit.control_x, outfit.cloth, fine):
            dst = tensor.Tensor(device, src.view.shape, host_visible=True)
            graph.output(graph.input(src), dst)
            views.append(dst)
        graph.compile().run(device)
        after, low, high = [read(buf.view) for buf in views]
        np.testing.assert_array_equal(after, q)
        np.testing.assert_allclose(low.reshape(2, 73, 46, 3), high.reshape(2, 145, 91, 3)[:, ::2, ::2], atol=1e-6)
        metrics = measure(outfit, q, sample(2))
        self.assertLess(metrics["angle"], .01)
        self.assertLess(metrics["gap"], .001)
        self.assertLess(metrics["penetration"], 1.)
        self.assertAlmostEqual(outfit.mass, .39206, places=4)
        # Both side seams stay closed on the rendered surface below the waist.
        front, back = low.reshape(2, 73, 46, 3)
        np.testing.assert_allclose(front[:33, ::45], back[::-1][:33, ::45], atol=1e-6)

        # The tracked view cancels forward travel for all three moving
        # drawables and leaves the local orbit and lateral sway intact.
        orbit = renderer.view()
        with direct.DrawScope(device) as frame:
            update.record(frame)
            poncho.draw_walk(frame, renderer, orbit, walk, nodes, 2.)
        world = np.eye(4)
        world[1, 3] = -walk.SPEED*walk.gait_time(2.)
        np.testing.assert_allclose(np.asarray(renderer.view()).T @ world, np.asarray(orbit).T, atol=1e-6)

    def test_poncho_drape(self):
        outfit = poncho.Outfit(device)
        renderer, walk, _, _ = poncho.scene_graph(device, outfit, device.allocate_image(64, 64))
        sample = walk.fixed_step_sampler(poncho.DT)
        # Both panels and the entire rope are free to settle from the first step.
        for tick in range(0, 90, 6):
            frame = device.draw_context()
            outfit.advance(frame, sample, tick, 6)
            frame.submit().wait()
        host = tensor.Tensor(device, outfit.cloth.view.shape, host_visible=True)
        graph = tensor.StreamGraph(device)
        graph.stage(outfit.shade)
        graph.output(graph.input(outfit.cloth), host)
        positions = tensor.Tensor(device, outfit.positions.view.shape, host_visible=True)
        graph.output(graph.input(outfit.positions), positions)
        graph.compile().run(device)
        front, back = read(host.view).reshape(2, 73, 46, 3)
        surface = read(host.view).reshape(-1, 3)
        rope = read(positions.view)[outfit.nc:]
        ring = rope[outfit.waist]
        fields, pose = outfit.body.collection.fields, sample(0)
        self.assertGreater(distances(surface, fields, pose).min(), 0.)
        # Include edge midpoints to catch an unsupported span between nodes.
        band = np.concatenate([ring, (ring[:-1]+ring[1:])/2])
        clearance = distances(band, fields, pose)
        self.assertGreater(clearance.min(), poncho.RADIUS)
        self.assertLess(np.median(clearance), .033)
        self.assertGreater(ring[:, 2].min(), 1.13)
        gap = np.linalg.norm(band[:, None]-surface, axis=2).min(axis=1)
        self.assertLess(np.median(gap), .018)
        self.assertGreater(np.median(gap), poncho.RADIUS)
        # A smooth seam alone can still bridge high above the upper arm.
        # Check both sides of each shoulder against the stationary body.
        for edge in (slice(0, 9), slice(-9, None)):
            cap = np.concatenate([front[-10:, edge], back[:10, edge]]).reshape(-1, 3)
            clearance = distances(cap, fields, pose)
            self.assertGreater(clearance.min(), 0.)
            self.assertLess(np.median(clearance), .022)

    def test_dropped_belt_stays_on_ground(self):
        # Drop an unstretched length of belt behind the walker at cruising
        # speed. Its downward impact is enough to arrest the horizontal slip.
        strand = [(i*.03, .9, .011) for i in range(-8, 9)]
        with patch.object(poncho, "belt", return_value=(strand, strand, [False]*len(strand))):
            outfit = poncho.Outfit(device)
        renderer, walk, _, _ = poncho.scene_graph(device, outfit, device.allocate_image(64, 64))
        sample = walk.fixed_step_sampler(poncho.DT)
        start = 2.5
        outfit.clock.view.buffer.set_data(0, np.float32(start).tobytes())
        velocities = np.zeros(outfit.velocity.view.shape, np.float32)
        velocities[outfit.nc:, 2] = -3.
        outfit.velocity.view.buffer.set_data(0, velocities.tobytes())
        steps = 24
        for i in range(0, steps, 6):
            frame = device.draw_context()
            outfit.advance(frame, sample, round(start/poncho.DT)+i, 6)
            frame.submit().wait()
        host = tensor.Tensor(device, outfit.positions.view.shape, host_visible=True)
        graph = tensor.StreamGraph(device)
        graph.output(graph.input(outfit.positions), host)
        graph.compile().run(device)
        rope = read(host.view)[outfit.nc:]
        world_y = rope[:, 1] - walk.SPEED*steps*poncho.DT
        # Allow for the 1 mm of free fall before the first impact.
        np.testing.assert_allclose(world_y, .9-walk.SPEED*.001/3, atol=.0005)
        np.testing.assert_allclose(rope[:, 2], .01, atol=.0001)

    def test_belt_rest_length(self):
        rope, rest, waist = poncho.belt()
        ring = np.asarray(rest)[waist]
        initial = np.asarray(rope)[waist]
        # Two segments separated by one edge should not repel one another
        # simply because the waistband has reached its rest length.
        lengths = np.linalg.norm(np.diff(ring, axis=0), axis=1)
        self.assertGreater(lengths.min(), 2*poncho.RADIUS)
        self.assertLess(lengths.sum(), np.linalg.norm(np.diff(initial, axis=0), axis=1).sum())
        # A band threaded through the flaring sides can lock the cloth as
        # the hands pull. Check the initial clearance along each segment.
        _, panels, _ = poncho.garment()
        edges = np.diff(initial, axis=0)
        for panel in panels:
            samples = np.asarray([panel.evaluate(i/32, j/64) for j in range(65) for i in range(33)])
            offset = samples[:, None] - initial[:-1]
            t = np.clip((offset*edges).sum(2)/(edges*edges).sum(1), 0., 1.)
            self.assertGreater(np.linalg.norm(offset-t[:, :, None]*edges, axis=2).min(), 2*poncho.RADIUS)

    def test_mixed_thickness(self):
        # Two probes at the same height above a tapered panel. Only the
        # thicker one touches. Two bare strands cross beyond the panel.
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (.25, .25, .010), (.5, .25, .010),
                  (2, 0, 0), (4, 0, 0), (3, -1, .015), (3, 1, .015)]
        radii = [.002, .004, .004, .009, .002, .009, .009, .009, .009]
        surface = physics.Surface(device, points, [(0, 1, 2)], segments=[(5, 6), (7, 8)])
        x = upload(points)
        for invalid in ([], radii[1:], [0.]*9, [float("nan")]*9):
            with self.assertRaises(ValueError):
                surface.index(x, radii=invalid)
        with self.assertRaises(ValueError):
            surface.index(x, radii=radii, query_radius=.015)
        index = surface.index(x, radii=radii)
        barrier = physics.NormalBarrier(1000)
        g = tensor.StreamGraph(device)
        fused, composed = [tensor.Tensor(device, (9, 3, 3), host_visible=True) for _ in range(2)]
        g.stage(index.contacts(x, .01, barrier))
        g.output(g.input(index.blocks), fused)
        pairs = index.contact_blocks(g, x, .01, barrier, capacity=8)
        g.output(g.input(index.blocks), composed)
        count = tensor.Tensor(device, (1,), dtype=pairs.count.dtype, host_visible=True)
        g.output(g.input(pairs.count), count)
        run = g.compile()
        for _ in range(2):  # Cold traversal and cache reuse.
            run.run(device)
            self.assertEqual(np.frombuffer(count.view.buffer.get_data(), np.uint32)[0], 2)
            blocks = read(fused.view)
            np.testing.assert_allclose(blocks, read(composed.view), atol=1e-7)
            forces = blocks[:, 0, 2]/.01**2
            np.testing.assert_allclose(forces[3:], [2, 0, -1.5, -1.5, 1.5, 1.5], atol=1e-5)
            self.assertAlmostEqual(float(forces.sum()), 0., places=5)

    def test_poncho_contact(self):
        rest, panels, mapping = poncho.garment()
        grid = poncho.ContactGrid(device, panels, mapping)
        # The hem surrounds both legs. Leave the armholes and neckline open.
        w, h = panels[0].shape
        front, back = np.asarray(mapping).reshape(2, h, w)
        np.testing.assert_array_equal(front[:12, [0, -1]], back[::-1][:12, [0, -1]])
        self.assertTrue((front[12:-1, [0, -1]] != back[::-1][12:-1, [0, -1]]).all())
        self.assertNotEqual(front[-1, w//2], back[0, w//2])
        self.assertGreater(np.ptp(np.asarray(rest)[front[-1], 0]), .7)
        # Six samples per shoulder and sixteen per side are shared.
        n = len(grid.points)
        self.assertEqual(n, 2*26*34-2*6-2*16)
        self.assertEqual(len(grid.faces), 4*25*33)
        self.assertEqual(set(np.ravel(grid.faces)), set(range(n)))

        # A load on the welded edge must reach both panels through the same
        # controls. A motion limit there must leave distant controls free.
        edge = 33*26+2
        forces = np.zeros((n, 3), np.float32)
        forces[edge] = (1., -2., .3)
        forces[-32] = (.5, .25, 1.)
        dist2 = np.ones(n, np.float32)
        dist2[edge] = 0.
        shift = np.broadcast_to([.2, -.5, .3], (n, 3))
        x, f, d, delta = map(upload, (rest, forces, dist2, shift))
        graph = tensor.StreamGraph(device)
        outputs = [grid.sample(graph, graph.input(x)), grid.transpose(graph, graph.input(f)),
                   grid.bounds(graph, graph.input(d)), grid.correction(graph, graph.input(delta))]
        buffers = [tensor.Tensor(device, expr.shape, host_visible=True) for expr in outputs]
        for expr, buf in zip(outputs, buffers):
            graph.output(expr, buf)
        graph.compile().run(device)
        points, loads, limits, correction = [read(buf.view) for buf in buffers]
        np.testing.assert_allclose(points, grid.points, atol=1e-6)
        np.testing.assert_allclose(loads.sum(0), forces.sum(0), atol=1e-6)
        self.assertAlmostEqual(float(np.vdot(points, forces)), float(np.vdot(rest, loads)), delta=1e-5)
        np.testing.assert_allclose(correction, np.broadcast_to(shift[0], correction.shape), atol=1e-6)
        shared = set(mapping[:len(mapping)//2]) & set(mapping[len(mapping)//2:])
        limited = set(np.flatnonzero(limits == 0))
        self.assertTrue(limited and limited <= shared)
        self.assertEqual(limited, set(np.flatnonzero(loads[:, 1] < 0)))

    def test_contact(self):
        m = physics.Model()
        m.add_static(physics.Plane(), position=(0, 0, -.01))
        b = m.add_shell(geom.BSplineSurface.rectangle(1, 1), collision_resolution=(5, 5))
        w = m.compile(device, physics.AVBD(continuous=True, contact_capacity=1), batch_size=2, contact_report=True)
        grid = w.sample_surface(b, (12, 15), instance=1)
        for _ in range(8):
            w.step(.01, 2)
        self.assertGreater(len(w.contact_report()), 0)
        grid.update()
        self.assertTrue(-.012 < read(grid.positions.view)[:, 2].min() < -.008)
        np.testing.assert_allclose(read(w.positions(b, 0)), read(w.positions(b, 1)), atol=1e-6)
        w.reset()
        np.testing.assert_allclose(read(w.positions(b)), m.panel(b).control_points, atol=1e-6)


if __name__ == "__main__":
    try:
        device = direct.Device(validation=True, graphics=True)
    except RuntimeError as e:
        if str(e) == "no Vulkan compute device found":
            sys.exit(77)
        raise
    unittest.main(verbosity=2)
