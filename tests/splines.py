# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Geometry, symbolic energy and Vulkan regression tests for spline shells."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from hotfish import direct, geom, physics, tensor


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
    unittest.main()
