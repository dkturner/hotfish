# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for tetrahedra, swept surface contact and vertex coloring."""

from array import array
from math import cos, dist, isfinite, sin
from struct import iter_unpack
import sys
import unittest

from hotfish import direct, geom, physics, tensor

NEO = physics.ElasticLaw.STABLE_NEO_HOOKEAN


def read(view):
    return list(iter_unpack("=fff", view.buffer.get_data(view.offset, view.byte_size)))


class SoftBodies(unittest.TestCase):
    def test_mesh_and_embedding(self):
        surface = geom.PolygonMesh.cuboid(1, 1, 1).to_triangle_mesh()
        mesh = physics.TetrahedralMesh.from_mesh(surface, .5)
        self.assertEqual(len(mesh.tetrahedra), 48)
        self.assertAlmostEqual(sum(mesh.volumes), 1.)
        self.assertEqual(len(mesh.boundary), 48)
        distorted = list(mesh.vertices)
        distorted[distorted.index((0.,0.,0.))] = (.35, .15, .02)
        coarse = physics.TetrahedralMesh(distorted, mesh.tetrahedra)
        self.assertGreater(coarse.improve_quality().quality, coarse.quality)
        self.assertTrue(geom.TriangleMesh(mesh.vertices, mesh.boundary).validate_solid())
        with self.assertRaises(ValueError):
            mesh.embed([(2, 2, 2)])
        with self.assertRaises(ValueError):
            physics.TetrahedralMesh([(0,0,0), (1,0,0), (0,1,0), (1,1,1e-10)], [(0,1,2,3)])
        with self.assertRaises(ValueError):
            physics.TetrahedralMesh.from_mesh(geom.TriangleMesh(surface.positions, surface.triangles[:-1]), .5)
        model = physics.Model()
        body = mesh.add_to(model, pose=physics.Pose((0, 0, 1)))
        world = model.compile(device)
        # An interior render triangle must follow an affine deformation exactly.
        tri = geom.TriangleMesh([(-.23,-.12,.1), (.13,.03,.1), (0,.2,.1)], [(0,1,2)])
        xyz, normals, update = mesh.bind_surface(device, world.positions(body), tri)
        graph = tensor.StreamGraph(device)
        output = [tensor.Tensor(device, (3,3), host_visible=True) for _ in range(2)]
        for source, target in zip((xyz, normals), output):
            graph.output(graph.input(source), target)
        update.run(device)
        graph.compile().run(device)
        for (x,y,z), p in zip(tri.positions, read(output[0].view)):
            self.assertLess(dist((x,y,z+1), p), 1e-6)
        for n in read(output[1].view):
            self.assertLess(dist(n, (0,0,1)), 1e-5)

    def test_energy_and_coupled_force(self):
        model = physics.Model(gravity=(0,0,0))
        model.add_static(physics.Plane(), position=(0,0,-5))
        points = [(0,0,0), (1,0,0), (0,1,0), (0,0,1)]
        material = physics.ElasticMaterial(density=24, young_modulus=1200, poisson_ratio=.2, law=NEO, damping=.001)
        body = model.add_solid(points, [(0,1,2,3)], material)
        x = tensor.input("position", (4,3))
        E, nu = tensor.parameter("E"), tensor.parameter("nu")
        energy = model.elastic_energy(body, x, E, nu)
        state = list(model.initial_state())
        state[4] = x[:, None, :]
        speed = tensor.input("velocity", (4,1,3))
        state[5] = speed
        v = model.coupled_step(state, None, 1e-4)[5]
        program = tensor.compile(device, [x, E, nu, speed], [energy, tensor.grad(energy, x), v])
        src = tensor.Tensor(device, (4,3))
        outputs = [tensor.Tensor(device, shape, host_visible=True) for shape in ((), (4,3), (4,1,3))]

        velocity = tensor.Tensor(device, (4,1,3))

        def evaluate(stretch, rate=0.):
            velocity.view.buffer.set_data(0, array('f', [0,0,0, rate,0,0, 0,0,0, 0,0,0]))
            src.view.buffer.set_data(0, array('f', [0,0,0, stretch,0,0, .1,1,0, 0,0,1]))
            program.run(device, [src.view, 1200., .2, velocity.view], [t.view for t in outputs])
            return memoryview(outputs[0].view.buffer.get_data()).cast("f")[0]

        derivative = (evaluate(.801)-evaluate(.799))/.002
        self.assertGreater(evaluate(-1.), evaluate(1.))
        evaluate(.8)
        gradient, speed = (read(t.view) for t in outputs[1:])
        self.assertAlmostEqual(gradient[1][0], derivative, delta=.02)
        for g, actual in zip(gradient, speed):
            self.assertLess(dist(tuple(-1e-4*f for f in g), actual), 1e-6)  # unit vertex masses

        # A tensile velocity adds an opposing viscous force to the elastic response.
        evaluate(.8, 1.)
        damped = read(outputs[2].view)
        self.assertLess(damped[1][0]-1., speed[1][0]-1e-6)

    def test_rotation_bending_and_twist(self):
        mesh = physics.TetrahedralMesh.box((.2,.2,1.), (1,1,4), origin=(-.1,-.1,0))
        model = physics.Model()
        body = mesh.add_to(model, material=physics.ElasticMaterial(law=NEO))
        x = tensor.input("beam", (len(mesh.vertices),3))
        E, nu = tensor.parameter("E"), tensor.parameter("nu")
        program = tensor.compile(device, [x,E,nu], [model.elastic_energy(body,x,E,nu)])
        src = tensor.Tensor(device, x.shape)
        result = tensor.Tensor(device, (), host_visible=True)

        def energy(transform):
            moved = [transform(*p) for p in mesh.vertices]
            self.assertGreater(min(mesh.volume_ratios(moved)), .8)
            src.view.buffer.set_data(0, array('f', (v for p in moved for v in p)))
            program.run(device, [src.view, 2000., .3], [result.view])
            return memoryview(result.view.buffer.get_data()).cast("f")[0]

        self.assertAlmostEqual(energy(lambda x,y,z: (z+1,y,-x)), 0., delta=1e-5)
        twist = energy(lambda x,y,z: (x*cos(z)-y*sin(z), x*sin(z)+y*cos(z), z))
        bend = energy(lambda x,y,z: ((1+x)*cos(z)-1, y, (1+x)*sin(z)))
        self.assertGreater(twist, .001)
        self.assertGreater(bend, .001)

    def test_drop(self):
        for multi in (False, True):
            mesh = physics.TetrahedralMesh.box((.1,)*3, origin=(-.05,-.05,.05))
            model = physics.Model()
            model.add_static(physics.Plane())
            body = mesh.add_to(model, material=physics.ElasticMaterial(
                law=NEO, young_modulus=2000, poisson_ratio=.42, damping=.002))
            world = model.compile(device, physics.AVBD(continuous=True, multi_workgroup=multi))
            world.set_elasticity(body, 2000, .42)
            heights = []
            for _ in range(15):
                world.step(1/60, substeps=8)
                p = read(world.positions(body))
                self.assertTrue(all(isfinite(j) and j > .019 for j in mesh.volume_ratios(p)))
                z = [row[2] for row in p]
                self.assertGreater(min(z), -.001)
                heights.append(max(z)-min(z))
            self.assertLess(min(heights), .08)
            self.assertGreater(heights[-1], .09)

    def test_vertex_velocities(self):
        mesh = physics.TetrahedralMesh.box((.1,)*3, cells=(1,1,1))
        model = physics.Model(gravity=(0,0,0))
        fixed = mesh.add_to(model)
        model.pin_vertices(fixed, range(len(mesh.vertices)))
        body = mesh.add_to(model)
        world = model.compile(device, batch_size=2)
        speeds = [(-1.5, -.3, -.2)] * len(mesh.vertices)
        with self.assertRaises(ValueError):
            world.set_vertex_velocities(body, speeds[:-1])
        with self.assertRaises(ValueError):
            world.set_vertex_velocities(body, [(0,0,float("nan")), *speeds[1:]])
        world.set_vertex_velocities(body, speeds, instance=1)
        world.set_vertex_velocities(fixed, speeds, instance=1)
        world.step(.01)
        for actual, rest in zip(read(world.positions(body, 1)), mesh.vertices):
            self.assertLess(dist(actual, tuple(x+.01*v for x,v in zip(rest, speeds[0]))), 1e-6)
        self.assertEqual(read(world.positions(fixed, 1)), read(world.positions(fixed, 0)))
        world.reset()
        world.step(.01)
        self.assertEqual(read(world.positions(body, 1)), read(world.positions(body, 0)))

    def test_compression_limit(self):
        # The unconstrained target is below the pinned base.
        model = physics.Model(gravity=(0,0,-2000))
        mesh = physics.TetrahedralMesh([(0,0,0),(.1,0,0),(0,.1,0),(0,0,.1)], [(0,1,2,3)])
        body = mesh.add_to(model, material=physics.ElasticMaterial(young_modulus=10, law=NEO))
        model.pin_vertices(body, [0,1,2])
        world = model.compile(device)
        world.step(.01)
        j, = mesh.volume_ratios(read(world.positions(body)))
        self.assertGreaterEqual(j, .01999)
        self.assertLess(j, .1)

    def test_solid_pair(self):
        # Two separate boundary meshes with >64 faces exercise the refitted tree.
        mesh = physics.TetrahedralMesh.box((.1,)*3)
        model = physics.Model(gravity=(0,0,0))
        mat = physics.ElasticMaterial(young_modulus=2000, law=NEO)
        a = mesh.add_to(model, material=mat)
        b = mesh.add_to(model, material=mat, pose=physics.Pose((0,0,.101)))
        counts = []
        for broad in (True, False):
            world = model.compile(device, physics.AVBD(soft_contact_distance=.002, broad_phase=broad),
                                  contact_report=True)
            world.step(1/480)
            hits = world.contact_report()
            counts.append(len(hits))
            self.assertGreater(len(hits), 0)
            self.assertTrue(all(h.body_a != h.body_b and h.impact_fraction is None for h in hits))
            self.assertLess(max(p[2] for p in read(world.positions(a))), .1)
            self.assertGreater(min(p[2] for p in read(world.positions(b))), .101)
        self.assertEqual(*counts)

    def test_many_workgroups(self):
        mesh = physics.TetrahedralMesh.box((.1,)*3, (6,)*3)
        model = physics.Model()
        body = mesh.add_to(model, material=physics.ElasticMaterial(law=NEO, young_modulus=2000))
        solver = physics.AVBD(multi_workgroup=True)
        with self.assertRaises(ValueError):
            model.compile(device, solver, batch_size=2)
        world = model.compile(device, solver)
        world.step(.01, substeps=2)
        p = read(world.positions(body))
        for (x,y,z), q in zip(mesh.vertices,p):
            self.assertLess(dist(q, (x,y,z-3*9.81*.005**2)), 1e-6)
        world.reset()
        world.step(.01, substeps=2)
        self.assertEqual(p, read(world.positions(body)))

    def test_soft_crossing(self):
        # The moving triangle crosses the entire pinned triangle in one step.
        base = [(-.1,-.1,0), (.1,-.1,0), (0,.1,0)]
        top = [(-.01,-.01,.05), (.01,-.01,.05), (0,.01,.05)]
        for same, multi in ((False, False), (False, True), (True, False)):
            model = physics.Model(gravity=(0,0,-1000))
            if same:
                a = b = model.add_shell(geom.TriangleMesh(base+top, [(0,1,2),(3,4,5)]))
            else:
                a, b = [model.add_shell(geom.TriangleMesh(p, [(0,1,2)])) for p in (base, top)]
            model.pin_vertices(a, [0,1,2])
            solver = physics.AVBD(continuous=True, self_contact=same, soft_contact_distance=.002,
                                  multi_workgroup=multi, contact_capacity=1)
            world = model.compile(device, solver, contact_report=True)
            world.step(.01)
            hits = world.contact_report()
            self.assertEqual(len(hits), 3)
            for hit in hits:
                self.assertEqual((hit.body_a, hit.body_b), (b, a))
                self.assertAlmostEqual(hit.impact_fraction, .47, places=4)
            for p, original in zip(read(world.positions(b))[-3:], top):
                self.assertLess(dist(p, (*original[:2], .003)), 1e-5)

    def test_swept_edges(self):
        # No vertex projects into the opposite triangle.
        model = physics.Model(gravity=(0,0,-1000))
        a = model.add_shell(geom.TriangleMesh([(-1,0,0),(1,0,0),(0,-.01,0)], [(0,1,2)]))
        model.pin_vertices(a,[0,1,2])
        model.add_shell(geom.TriangleMesh([(0,-1,.05),(0,1,.05),(.01,0,.05)], [(0,1,2)]))
        world = model.compile(device, physics.AVBD(continuous=True, soft_contact_distance=.002), contact_report=True)
        world.step(.01)
        self.assertTrue(any(abs(h.impact_fraction-.47) < 1e-4 for h in world.contact_report()))

    def test_rotating_wall(self):
        # A full turn has identical endpoint poses. Both spheres meet the
        # moving slab simultaneously, well before the end of the step.
        from math import pi
        model = physics.Model(gravity=(0,0,0))
        blade = model.add_kinematic(physics.Box((1,.004,.2)))
        for z in (-.04, .04):
            model.add_rigid(physics.Sphere(.015), mass=1, position=(0,.3,z))

        def first(steps):
            world = model.compile(device, physics.AVBD(continuous=True), contact_report=True)
            for i in range(steps):
                angle = pi*(i+1)/steps
                world.set_kinematic_pose(blade, physics.Pose((0,0,0), (0,0,sin(angle),cos(angle))),
                                         angular_velocity=(0,0,200*pi))
                world.step(.01/steps)
                impacts = [h.impact_fraction for h in world.contact_report() if h.impact_fraction is not None]
                if impacts:
                    self.assertEqual(len(impacts), 2)
                    self.assertAlmostEqual(*impacts, places=5)
                    return (i+impacts[0])/steps
            self.fail("missed rotating slab")

        self.assertAlmostEqual(first(1), first(128), delta=.0001)

    def test_moving_vertices_against_thin_wall(self):
        model = physics.Model(gravity=(0,0,0))
        model.add_static(physics.Box((1,1,.002)))
        body = model.add_shell(geom.TriangleMesh([(-.01,-.01,.05),(.01,-.01,.05),(0,.01,.05)], [(0,1,2)]))
        world = model.compile(device, physics.AVBD(continuous=True), contact_report=True)

        def first(steps):
            world.reset()
            world.set_vertex_velocities(body, [(1,0,-10)]*3)
            for i in range(steps):
                world.step(.01/steps)
                hits = world.contact_report()
                if hits:
                    self.assertEqual(len(hits), 3)
                    self.assertGreater(min(p[2] for p in read(world.positions(body))), 0)
                    return [(i+hit.impact_fraction)/steps for hit in hits]
            self.fail("missed moving vertices")

        for coarse, fine in zip(first(1), first(128), strict=True):
            self.assertAlmostEqual(coarse, fine, places=4)

    def test_thin_rigid(self):
        model = physics.Model(gravity=(0,0,-1000))
        model.add_static(physics.Box((1,1,.002)))
        body = model.add_shell(geom.TriangleMesh([(-.01,-.01,.05),(.01,-.01,.05),(0,.01,.05)], [(0,1,2)]))
        world = model.compile(device, physics.AVBD(continuous=True), contact_report=True)
        world.step(.01)
        self.assertEqual(len(world.contact_report()), 3)
        for hit in world.contact_report():
            self.assertAlmostEqual(hit.impact_fraction, .485, places=4)
        self.assertGreater(min(p[2] for p in read(world.positions(body))), 0)


if __name__ == "__main__":
    try:
        device = direct.Device(validation=True)
    except RuntimeError as e:
        if str(e) == "no Vulkan compute device found":
            sys.exit(77)
        raise
    unittest.main()
