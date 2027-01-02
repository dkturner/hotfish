# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Drape a B-spline poncho and cinch an elastic rope belt without pins.

Drag to orbit. The cloth and the Cosserat rope share a single contact
index. The pre-threaded knot tightens as the strand relaxes. The walk
starts after the garment settles. The camera follows forward travel
while leaving the hip sway and swinging rope ends visible.
"""

import argparse
from itertools import chain
from math import cos, dist, isfinite, pi, sin
from statistics import median_high
from time import perf_counter

from hotfish import direct, geom, linalg, physics, pyscene, tensor

from cloth_dat import CHARACTER, FIELDS, Walk, read_fields
from cloth import make_background
from cloth_ogc import upload
from cosserat_rods import rope_mesh

DT = 1 / 360
MAX_STEPS = 8
CENTER = (.028, -.044)
EYE, TARGET = (.62, -2.82, 1.34), (0, -.05, .99)
SWEEPS = 3
RADIUS = .009
SHOULDER = .40
SETTLING, WALK_START = .4, 1.10


def garment():
    """Join the shoulders and lower sides, leaving the neck and armholes open."""
    points, panels, ids = [], [], []
    width, length = 16, 23
    flat = geom.BSplineSurface.rectangle(1, 1, spans=(width-1, length-1), degree=2)
    for back in (False, True):
        start = len(ids)
        for j in range(length+1):
            row = length-j if back else j
            for i in range(width+1):
                u = 2*i/width-1
                # Slope the starting panels over the arms without changing the flat cut.
                drop, depth = .095*u*u, .205-.035*u*u
                if row < 18:
                    z = .83 + .036*row - drop*max(0., (row-12)/6)
                    wrap = min(1., (18-row)/7)**2
                    flare = max(0., 1-row/11)
                    x = (1-wrap)*SHOULDER*u + wrap*(.215+.072*flare)*sin(pi/2*u)
                    depth = (1-wrap)*depth + wrap*(.175+.103*flare)*cos(pi/2*u)
                else:
                    # Shorten the arc towards each sleeve and stop short of the neck.
                    neck = max(0., 1-(u/.5)**2)
                    angle = (row-18)/(length-18)*(pi/2-.75*neck)
                    x = SHOULDER*u
                    depth *= cos(angle)
                    if row == length-1 and abs(u) >= .5:
                        angle = pi/2  # Horizontal cross-seam tangent.
                    z = 1.48-drop+(.242-.16*u*u)*sin(angle)
                side = i in (0, width) and row <= 11
                if back and (side or (j == 0 and abs(u) >= .5)):
                    ids.append(row*(width+1)+i)
                else:
                    ids.append(len(points))
                    points.append((CENTER[0]+x, CENTER[1]+(depth if back else -depth), z))
        panels.append(geom.BSplineSurface([points[k] for k in ids[start:]],
                                          flat.knots_u, flat.knots_v, flat.degree))
    return points, panels, ids


def cutting_pattern(panel, back):
    """Flat half-pattern in metres. Flare the hem and cut out the collar."""
    w, h = panel.shape
    points = []
    for j in range(h):
        row = h-1-j if back else j
        for i in range(w):
            u = 2*i/(w-1)-1
            width = .26+.186*max(0., 1-row/11)+(.35-.26)*min(1., max(0., (row-11)/7))
            y = .038*min(row, 18)+.052*max(0, row-18)
            y -= .086*max(0., 1-4*u*u)*max(0., (row-18)/5)
            y -= .038*18+.052*5
            y += .065*u*u*min(1., (h-1-row)/5)  # Taper the sleeve edge.
            points.append((width*u, -y if back else y, 0.))
    return geom.BSplineSurface(points, panel.knots_u, panel.knots_v, panel.degree)


def wool():
    # Illustrative woven cloth. At 2% Green strain the warp and weft
    # resultants are 12 and 17 N/m. Low compression moduli approximate
    # buckling into wrinkles finer than the spline grid can resolve.
    return physics.FabricMaterial(area_density=.32, warp_stiffness=600, weft_stiffness=850,
                                  shear_stiffness=2, bending_stiffness=.000045, damping=.005,
                                  bending_damping=.003, warp_bending_stiffness=.000035,
                                  weft_bending_stiffness=.000060, twist_stiffness=.000040,
                                  warp_compression_stiffness=.6, weft_compression_stiffness=.85)


class ContactGrid:
    """Map shared controls to collision samples and return loads by the transpose."""

    def __init__(self, device, panels, mapping, resolution=(25, 33), patterns=None):
        w, h = resolution
        self.points, self.faces, self.bases = [], [], []
        self.shoulders = ([], [])
        grid, rest = [], []
        for side, panel in enumerate(panels):
            pattern = patterns[side] if patterns else panel
            samples = []
            for j in range(h+1):
                for i in range(w+1):
                    uv = (i/w, j/h)
                    point = panel.evaluate(*uv)
                    # Keep both flat pattern positions for the area calculation
                    # even where the panels share a single collision vertex.
                    front = (h-j)*(w+1)+i
                    rest.append(pattern.evaluate(*uv))
                    if side and dist(point, self.points[front]) < 1e-6:
                        grid.append(front)
                    else:
                        grid.append(len(self.points))
                        self.points.append(point)
                        samples.append(uv)
                    if (j if side else h-j) <= 4 and min(i, w-i) <= 4:
                        self.shoulders[i > w/2].append(grid[-1])
                    if i and j:
                        c = len(grid)-1
                        a, b, d = c-w-2, c-w-1, c-1
                        self.faces.extend(((a, b, c), (a, c, d)))
            self.bases.append(panel.basis(samples))

        # Lump the rest area of each triangle onto its three vertices. Density
        # cancels in the mass-weighted transfer of displacements and impulses.
        areas = [0.]*len(self.points)
        for face in self.faces:
            a, b, c = (rest[i] for i in face)
            u = [x-y for x, y in zip(b, a)]
            v = [x-y for x, y in zip(c, a)]
            share = sum((u[i]*v[j]-u[j]*v[i])**2 for i, j in ((1, 2), (2, 0), (0, 1)))**.5/6
            for i in face:
                areas[grid[i]] += share
        self.faces = [tuple(grid[i] for i in face) for face in self.faces]
        self.mapping = upload(device, (len(mapping),), mapping, "I")
        self.count = max(mapping)+1
        split = self.bases[0].count
        self.rows = [upload(device, (len(r),), r, "I") for r in (range(split), range(split, len(areas)))]
        self.areas = upload(device, (len(areas), 1), areas)
        # Collect the nonzero support of each sample for local motion bounds.
        controls, samples = [], []
        control_areas = [0.]*self.count
        offset = 0
        for side, b in enumerate(self.bases):
            for j, (i, weight) in enumerate(zip(b.indices, b.weights)):
                if weight > 0:
                    control = mapping[side*b.size+i]
                    sample = offset+j//b.width
                    controls.append(control)
                    samples.append(sample)
                    control_areas[control] += weight*areas[sample]
            offset += b.count
        if min(control_areas) <= 0:
            raise ValueError("contact grid must cover every control")
        self.control_areas = upload(device, (self.count, 1), control_areas)
        self.controls = upload(device, (len(controls),), controls, "I")
        self.samples = upload(device, (len(samples),), samples, "I")

    def bounds(self, g, dist2):
        # Nonnegative basis weights sum to one. Bounding each contributing
        # control by the sample's radius therefore also bounds that sample.
        return tensor.scatter_min(g.input(self.controls), dist2[g.input(self.samples)], self.count)

    def sample(self, g, controls):
        panels = controls[g.input(self.mapping)].reshape(2, -1, 3)
        return tensor.concat([b.apply(panels[i]) for i, b in enumerate(self.bases)])

    def transpose(self, g, values):
        rows = [b.transpose_apply(values[g.input(r)]) for b, r in zip(self.bases, self.rows)]
        return tensor.scatter_sum(g.input(self.mapping), tensor.concat(rows), self.count)

    def correction(self, g, change):
        return self.transpose(g, change*g.input(self.areas))/g.input(self.control_areas)


def sample_panels(device, panels, controls, mapping, resolution=(45, 72)):
    """Sample positions and analytic normals independently of the contact grid."""
    w, h = resolution
    samples = [(i/w, j/h) for j in range(h+1) for i in range(w+1)]
    basis = panels[0].basis(samples)
    uv, faces = [], []
    for side in range(2):
        for i, (u, v) in enumerate(samples):
            a = len(uv)
            uv.append((u, (side+v)/2))
            if i % (w+1) < w and v < 1:
                faces.extend(((a, a+1, a+w+2), (a, a+w+2, a+w+1)))
    positions, normals = (tensor.Tensor(device, (len(uv), 3)) for _ in range(2))
    graph = tensor.StreamGraph(device)
    x = graph.input(controls)[graph.input(mapping)].reshape(2, -1, 3)

    def sample(op):
        return tensor.materialize(tensor.concat([op.apply(x[side]) for side in range(2)]))

    du, dv = sample(basis.du), sample(basis.dv)
    n = tensor.stack([du[:, i]*dv[:, j]-du[:, j]*dv[:, i] for i, j in ((1, 2), (2, 0), (0, 1))])
    graph.output(sample(basis), positions)
    graph.output(n / tensor.maximum(tensor.norm(n, axis=1), 1e-8)[:, None], normals)
    return uv, faces, positions, normals, graph.compile()


def belt():
    """Trace the two interlocked bights of a loose reef knot in one strand."""
    # Each bight runs from the waist out to the tip. The right-hand end
    # threads through the left loop twice with opposite directions.
    left = [(-.125, -.025, .03), (-.064, 0, .033), (.025, 0, .033),
            (.058, 0, .025), (.074, 0, 0), (.058, 0, -.025), (.025, 0, -.033),
            (-.068, 0, -.033), (-.14, .016, -.065), (-.255, .026, -.375)]
    right = [(.125, -.025, .03), (.091, .034, .018), (.02, .034, .014),
             (.0, .0, .014), (-.015, -.030, .014), (-.034, -.032, .05),
             (-.043, 0, .067), (-.052, .032, .051), (-.055, .034, 0),
             (-.052, .032, -.051), (-.043, 0, -.067), (-.034, -.032, -.05),
             (-.015, -.030, -.014), (0, 0, -.014), (.02, .034, -.014),
             (.088, .034, -.02), (.15, .045, -.10), (.235, .045, -.40)]

    def bight(points):
        return [(.70*x, .8*d, .86*z) for x, d, z in points]

    curve = list(reversed(bight(left)))
    begin = len(curve)-1
    intervals, gap = 34, .325
    for i in range(1, intervals):
        a = gap + (2*pi-2*gap)*i/intervals
        curve.append((-.273*sin(a), .233*cos(a)-.233, .03))
    end = len(curve)
    curve.extend(bight(right))
    points, tight, on_waist = [], [], []

    def append(point, waist):
        x, d, z = point
        points.append(point)
        tight.append((.53*x, .53*(d+.233)-.233, z) if waist else (.71*x, .86*d-.09, .9*z))
        on_waist.append(waist)

    for i, (a, b) in enumerate(zip(curve, curve[1:])):
        waist = begin <= i < end
        # A subdivided waist segment would shorten to less than a rope diameter.
        steps = 1 if waist else max(1, round(dist(a, b)/.030))
        for k in range(steps):
            append(tuple(x+(y-x)*k/steps for x, y in zip(a, b)), waist)
    append(curve[-1], False)

    # Start below the armholes, clear of both flared panel edges.
    def world(coords):
        return [(CENTER[0]+x, CENTER[1]-.233-depth, 1.19+z) for x, depth, z in coords]

    return world(points), world(tight), on_waist


class Outfit:
    def __init__(self, device, refinement=1, contact=(25, 33), render=(45, 72)):
        cloth, panels, mapping = garment()
        patterns = [cutting_pattern(panel, side) for side, panel in enumerate(panels)]
        if refinement > 1:
            # Knot insertion preserves the initial geometry and rest metric.
            for panel in panels + patterns:
                panel.refine(refinement, refinement)
            cloth, mapping = [], []
            w = panels[0].shape[0]
            for side, panel in enumerate(panels):
                for i, point in enumerate(panel.control_points):
                    front = (panel.shape[1]-1-i//w)*w+i%w
                    if side and dist(point, cloth[front]) < 1e-6:
                        mapping.append(front)
                    else:
                        mapping.append(len(cloth))
                        cloth.append(point)
        self.panels, self.mapping = panels, mapping
        grid = ContactGrid(device, panels, mapping, contact, patterns)
        self.faces = grid.faces
        self.shoulders = grid.shoulders
        k = len(cloth)
        rope, tight, waist = belt()
        self.waist = waist
        points = grid.points + rope
        nc, nr, n = len(grid.points), len(rope), len(points)
        self.nc = nc
        shape = (n, 3)
        self.segments = [(i, i+1) for i in range(nc, n-1)]
        self.positions = upload(device, shape, chain.from_iterable(points))
        self.velocity = upload(device, shape, [0.]*(3*n))
        current, projected = (tensor.Tensor(device, shape) for _ in range(2))
        self.projected = projected
        self.current = current
        self.clock = upload(device, (1,), [0.])
        surface = physics.Surface(device, points, self.faces, segments=self.segments)
        index = surface.index(current, radii=[.003]*nc + [RADIUS]*nr, query_radius=.046)
        self.index = index
        self.rods = physics.Rods(device, tight, stretch=70., bend=.00009, density=.026)
        self.rods.set_pose(rope)
        panel_ids = grid.mapping
        self.control_x = upload(device, (k, 3), chain.from_iterable(cloth))
        control_v = upload(device, (k, 3), [0.]*(3*k))
        accepted = tensor.Tensor(device, (k, 3))
        cloth_ids = upload(device, (nc,), range(nc), "I")
        rope_ids = upload(device, (nr,), range(nc, n), "I")
        model = physics.Model()
        material = wool()
        bodies = [model.add_shell(pattern, material) for pattern in patterns]
        masses = [0.]*k
        for i, mass in zip(mapping, chain.from_iterable(map(model.fabric_masses, bodies))):
            masses[i] += mass
        self.mass = sum(masses)
        mass = upload(device, (k, 1, 1), masses)
        w, h = panels[0].shape
        start = w*h
        # For matching clamped knots, C1 means a - 2b + c = 0 across
        # each welded triple. Project in the lumped mass metric.
        self.seams, factors, groups = [], [], list(range(k))
        for i in range(w):
            a, b, c = mapping[start-2*w+i], mapping[start-w+i], mapping[start+w+i]
            if b == mapping[start+i]:
                self.seams.append((a, b, c))
                denom = 1/masses[a]+4/masses[b]+1/masses[c]
                factors.extend([1/masses[a]/denom, -2/masses[b]/denom, 1/masses[c]/denom])
                groups[a] = groups[c] = b
        count = len(self.seams)
        seam_ids = upload(device, (count*3,), chain.from_iterable(self.seams), "I")
        factors = upload(device, (count, 3, 1), factors)
        groups = upload(device, (k,), groups, "I")
        target = tensor.Tensor(device, (k, 3))
        rope_target = tensor.Tensor(device, (nr, 3))
        rope_blocks = tensor.Tensor(device, (nr, 3, 3))
        rope_step = self.rods.position_sweep(rope_target, DT, blocks=rope_blocks)
        rotate = self.rods.orientation_sweep()
        basis = upload(device, (3, 3), [1, 0, 0, 0, 1, 0, 0, 0, 1])
        graph = tensor.StreamGraph(device)
        x, v = graph.input(self.positions), graph.input(self.velocity)
        old = graph.input(self.control_x)
        # Integrate linear air resistance (N s/m³) per unit area.
        # Integrate in a translating frame to keep coordinates near the SDFs.
        # The frame accelerates along -Y during the smooth start to the walk.
        u = tensor.minimum(1., tensor.maximum(0., (graph.input(self.clock)-WALK_START)/Walk.RAMP))
        acceleration = (6*Walk.SPEED/Walk.RAMP)*u*(1-u)
        kick = DT*(acceleration*graph.input(basis)[1] - 9.81*graph.input(basis)[2])
        drag = 1+DT*3.5/material.area_density
        graph.output(old + DT*(graph.input(control_v)+kick)/drag, target)
        rows = graph.input(rope_ids)
        # Dissipate the initial elastic recoil without prescribing any positions.
        damping = 2 + 65*tensor.maximum(0., 1-graph.input(self.clock)/SETTLING)
        goal = x[rows] + DT*(v[rows]+kick)/(1+DT*damping)
        graph.output(old, accepted)
        graph.output(x, current)
        graph.output(goal, rope_target)
        graph.output(graph.input(self.clock)+DT, self.clock)

        def move(g, candidate, strand_goal):
            dist2 = g.input(index.squared_distances)
            q = g.input(accepted)
            ids = g.input(seam_ids)
            candidate = tensor.materialize(candidate)
            tri = candidate[ids].reshape(count, 3, 3)
            error = tri[:, 0, :] - 2*tri[:, 1, :] + tri[:, 2, :]
            projection = (g.input(factors)*error[:, None, :]).reshape(-1, 3)
            smooth = candidate - tensor.scatter_sum(ids, projection, k)
            g.output(physics.bound_displacement(q, smooth, grid.bounds(g, dist2), groups=g.input(groups)), accepted)
            rows = g.input(rope_ids)
            strand = physics.bound_displacement(g.input(current)[rows], strand_goal, dist2[rows])
            g.output(tensor.concat([grid.sample(g, q), strand]), current)

        graph.stage(index.bounds())
        # Start with inertial transport. Gravity enters through the residual
        # so an equilibrium remains fixed even with a finite sweep budget.
        # Warm-start sticking contacts with the strand's mean velocity.
        # This preserves translation even for close links inside the knot.
        # All links retain their individual inertial targets in the solve.
        gap2 = graph.input(index.squared_distances)[rows] - (2*RADIUS)**2
        flight = tensor.minimum(1., tensor.maximum(0., gap2/.00015))
        drift = x[rows] + (DT/nr)*tensor.sum(v[rows], 0)
        prediction = drift + flight[:, None]*(goal - drift)
        move(graph, old + DT*graph.input(control_v)/drag, prediction)
        self.begin = graph.compile()

        step = tensor.StreamGraph(device)
        step.stage(index.contacts(self.positions, DT, physics.NormalBarrier(3400), physics.Coulomb(.75, .008)))
        p = step.input(accepted)
        # Assemble physical blocks on shared rows. The shell solve applies
        # stiffness across every overlapping basis function in both panels.
        blocks = grid.transpose(step, step.input(index.blocks)[step.input(cloth_ids)])
        inertia = physics.inertia_block(p, step.input(target), drag)
        blocks = blocks + inertia.packed()*step.input(mass)
        external = physics.VertexBlock.unpack(tensor.materialize(blocks))
        delta = model.fabric_solve(p, step.input(self.control_x), DT, external, mapping=mapping)
        rows = step.input(rope_ids)
        step.output(step.input(current)[rows], self.rods.positions)
        step.output(step.input(index.blocks)[rows], rope_blocks)
        step.stage(rope_step)
        strand = step.input(current)[rows]
        move(step, p + .35*delta, strand + .8*(step.input(self.rods.positions)-strand))
        step.output(step.input(current)[step.input(rope_ids)], self.rods.positions)
        step.stage(rotate)
        step.output(step.input(self.positions), projected)
        self.sweep = step.compile()

        # Return only the character's correction and friction impulse to the
        # controls. Transferring absolute positions would smooth out the folds.
        graph = tensor.StreamGraph(device)
        graph.stage(index.bounds())
        rows, rope_rows = graph.input(cloth_ids), graph.input(rope_ids)
        body, before = graph.input(projected), graph.input(index.reference)
        speed = (before-graph.input(self.positions))/DT
        impulse = graph.input(self.velocity)-speed
        q = graph.input(accepted)
        old_q = graph.snapshot(q)
        # A single area average dilutes an isolated contact at a free edge.
        # Resample the correction and transfer the unmet normal displacement.
        required = graph.snapshot((body-before)[rows])
        change = graph.snapshot(grid.correction(graph, required))
        achieved = grid.sample(graph, change)
        depth2 = tensor.sum(required*required, 1)
        ratio = tensor.sum(achieved*required, 1)/tensor.maximum(depth2, 1e-20)
        unmet = required*tensor.maximum(0., 1-ratio)[:, None]
        # Normalize the residual by contacting area. Cap the amplification
        # for controls with only a sliver of support in contact.
        active = tensor.greater(depth2, 0.)[:, None]
        area = graph.input(grid.areas)
        support = grid.transpose(graph, active*area)
        residual = grid.transpose(graph, unmet*area)/tensor.maximum(.15*graph.input(grid.control_areas), support)
        change = graph.snapshot(change + residual)
        move(graph, old_q+change, body[rope_rows])

        def reached(actual, requested):
            error = tensor.norm(actual-requested, axis=1)
            return tensor.maximum(0., 1-error/tensor.maximum(tensor.norm(requested, axis=1), 1e-7))[:, None]

        cloth_v = (old_q-graph.input(self.control_x))/DT
        cloth_v = cloth_v + reached(q-old_q, change)*grid.correction(graph, impulse[rows])
        graph.output(cloth_v, control_v)
        rope_fraction = reached((graph.input(current)-before)[rope_rows], (body-before)[rope_rows])
        rope_v = speed[rope_rows] + rope_fraction*impulse[rope_rows]
        graph.output(tensor.concat([grid.sample(graph, graph.input(control_v)), rope_v]), self.velocity)
        self.project = graph.compile()
        graph = tensor.StreamGraph(device)
        graph.output(graph.input(accepted), self.control_x)
        graph.output(graph.input(current), self.positions)
        graph.output(graph.input(current)[graph.input(rope_ids)], self.rods.positions)
        self.finish = graph.compile()

        self.uv, self.triangles, self.cloth, self.normals, self.shade = sample_panels(
            device, panels, self.control_x, panel_ids, render)

    def set_body(self, device, fields):
        collection = physics.SDFCollection(device, fields, MAX_STEPS, region=((-1., -1., .2), (1., 1., 2.)))
        self.body = physics.SurfaceProjection(collection, self.faces, self.projected.view,
                                              self.velocity.view, self.current.view, segments=self.segments,
                                              clearance=.008, friction=.38, floor=.01)
        self.body.floor_friction = .75

    def advance(self, frame, sample, tick, steps):
        slot = frame.frame_slot()
        poses = [sample(max(0, tick+i-round(WALK_START/DT))) for i in range(steps+1)]
        self.body.prepare(slot, poses)
        for i in range(steps):
            # A stationary floor moves along +Y in the walker's frame.
            t = (tick+i)*DT-WALK_START
            self.body.floor_velocity = (0., Walk.SPEED*(Walk.gait_time(t+DT)-Walk.gait_time(t))/DT)
            self.begin.record(frame)
            for _ in range(SWEEPS):
                self.sweep.record(frame)
                self.body.record(frame, i+1, DT)
                self.project.record(frame)
            self.finish.record(frame)


def fabric(scene):
    """A woven blue cloth with ivory selvedges, a neck border and patterned hems."""
    pixels = bytearray()
    for y in range(800):
        for x in range(256):
            u, v = min(x, 255-x), min(y, 799-y)
            neck = max(51-u, 399-v)
            color = (20, 96, 124)
            if u < 4 or 6 <= u < 8 or v < 6 or 12 <= v < 15 or 33 <= v < 36 or 0 <= neck < 6:
                color = (242, 204, 129)
            elif 15 <= v < 33:
                diamond = abs(x % 16 - 8) + abs(v-24)
                color = (242, 204, 129) if 4 <= diamond <= 7 else (12, 47, 67)
            elif u < 12 or v < 41 or 0 <= neck < 10:
                color = (12, 47, 67)
            thread = .86 + .07*(x%2) + .07*(y%2)
            pixels.extend(int(c*thread) for c in color)
    texture = scene.add_texture(scene.add_resource(b"P6\n256 800\n255\n"+pixels))
    material = scene.add_material("pbr").set_param("roughnessFactor", .85).set_param("metallicFactor", 0.)
    material.set_param("baseColorFactor", (1, 1, 1, 1))
    return material.bind_texture("baseColorTexture", texture)


def scene_graph(device, outfit, target=None):
    scene = pyscene.Scene()
    builder = scene.add_renderer()
    background = builder.add_drawable(make_background(scene))
    person = builder.add_drawable(scene.load_blender(CHARACTER))
    mesh = scene.add_triangle_mesh([(0, 0, 0)]*len(outfit.uv), outfit.triangles, texcoords=outfit.uv,
                                   normals=[(0, 0, 1)]*len(outfit.uv))
    cloth = builder.add_drawable(scene.add_apply("Poncho").set(fabric(scene)).then(mesh))
    builder.bind_vertex_buffer(mesh, "position", outfit.cloth.view)
    builder.bind_vertex_buffer(mesh, "normal", outfit.normals.view)
    tube, material, positions, normals, update = rope_mesh(scene, device, outfit.rods, RADIUS, 12)
    rope = builder.add_drawable(scene.add_apply("Belt").set(material).then(tube))
    builder.bind_vertex_buffer(tube, "position", positions.view)
    builder.bind_vertex_buffer(tube, "normal", normals.view)
    renderer = builder.create(device, device.add_render_pass(target)) if target else builder.create(device)
    renderer.camera(EYE, TARGET)
    rigs = [renderer.rig(person, i) for i in range(renderer.rig_count(person))]
    walk = Walk(device, rigs, travelling=True)
    outfit.set_body(device, read_fields(FIELDS, rigs[0]))
    return renderer, walk, update, [renderer.drawable(i) for i in (background, person, cloth, rope)]


def fit_gaps(outfit, data, pose):
    """Measure shoulder and belt clearance against the current bone grids."""
    fields = [(linalg.inverse(pose[f.joint]), f.grid) for f in outfit.body.collection.fields]

    def distance(point):
        best = float("inf")
        world = linalg.Vec4f(*point, 1.)
        for inverse, grid in fields:
            local = tuple(inverse*world)[:3]
            if all(0 <= x-o <= (n-1)*grid.voxel_size for x, o, n in zip(local, grid.origin, grid.size)):
                best = min(best, grid.sample(local)[0])
        return best

    gap = max(median_high(distance(data[3*i:3*i+3]) for i in side) for side in outfit.shoulders)
    rope = data[3*outfit.nc:]
    band = [rope[3*i:3*i+3] for i, waist in enumerate(outfit.waist) if waist]
    midpoints = [tuple((x+y)/2 for x, y in zip(a, b)) for a, b in zip(band, band[1:])]
    belt = [distance(p) for p in band + midpoints]
    return gap, median_high(belt), min(belt)


def headless(frames, adapter="", validation=False, check=False):
    device = direct.Device(graphics=True, adapter=adapter, validation=validation)
    outfit = Outfit(device)
    renderer, walk, _, _ = scene_graph(device, outfit, device.allocate_image(64, 64))
    sample = walk.fixed_step_sampler(DT)
    positions = tensor.Tensor(device, outfit.positions.view.shape, host_visible=True)
    graph = tensor.StreamGraph(device)
    graph.output(graph.input(outfit.positions), positions)
    pairs = outfit.index.pairs(graph, 4096, ogc=True)
    count = tensor.Tensor(device, (1,), dtype=pairs.count.dtype, host_visible=True)
    ids = tensor.Tensor(device, pairs.vertices.shape, dtype=pairs.vertices.dtype, host_visible=True)
    graph.output(graph.input(pairs.count), count)
    graph.output(graph.input(pairs.vertices), ids)
    read = graph.compile()
    steps = round(1/(60*DT))
    for i in range(frames):
        frame = device.draw_context()
        outfit.advance(frame, sample, i*steps, steps)
        frame.submit().wait()
        if i+1 not in (int(60*SETTLING), int(60*WALK_START)-1, frames):
            continue
        read.run(device)
        data = memoryview(positions.view.buffer.get_data()).cast("f")
        if not all(map(isfinite, data)):
            raise ArithmeticError("nonfinite garment or rope")
        rope = data[3*outfit.nc:]
        waist = [z for z, on_waist in zip(rope[2::3], outfit.waist) if on_waist]
        total = memoryview(count.view.buffer.get_data()).cast("I")[0]
        if total > pairs.capacity:
            raise ArithmeticError("contact diagnostic overflow")
        vertices = memoryview(ids.view.buffer.get_data()).cast("I")
        rows = (vertices[j:j+4] for j in range(0, 4*total, 4))
        # Count only contacts between opposite bights, excluding near neighbours.
        first = outfit.nc + outfit.waist.index(True)
        last = first + len(waist)
        mixed = knot = 0
        for row in rows:
            lo, hi = min(row), max(row)
            mixed += lo < outfit.nc <= hi
            knot += outfit.nc <= lo < first and last <= hi
        seconds = (i+1)/60
        phase = "settle" if seconds < WALK_START else "walk"
        pose = sample(max(0, (i+1)*steps-round(WALK_START/DT)))
        shoulder, belt, minimum = fit_gaps(outfit, data, pose)
        height = sum(waist)/len(waist)
        print(f"{seconds:.2f} s · {phase} · end span {dist(rope[:3], rope[-3:]):.3f} m · "
              f"waist height {height:.3f} m · {mixed} cloth–rope contacts · {knot} knot contacts · "
              f"shoulder gap {1000*shoulder:.3f} mm · belt centre {1000*belt:.3f} mm from body", flush=True)
        if check and seconds >= WALK_START:
            if not mixed or not knot or not 1.13 <= height <= 1.30:
                raise ArithmeticError("belt lost contact or slipped off the waist")
            # Allow the cloth to lift briefly as the arms swing.
            if shoulder > .030 or belt > .033 or minimum < RADIUS:
                raise ArithmeticError("poor fit at the shoulders or waist")


def draw_walk(frame, renderer, local_view, walk, nodes, seconds):
    """Follow forward travel while keeping hip sway visible in the frame."""
    walk.record(frame, seconds)
    travel = Walk.SPEED*Walk.gait_time(seconds)
    # Track only forward travel. Keep the orbit in local coordinates
    # so dragging, zooming and panning stay relative to the walker.
    view = linalg.Mat4f(*(linalg.Vec4f(*column) for column in local_view))
    view[3] = view[3] + travel*view[1]
    renderer.camera(view)
    world = linalg.translation(linalg.Vec3f(0, -travel, 0))
    nodes[0].draw(frame)
    for node in nodes[1:]:
        node.draw(frame, world)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Report contact and belt motion without a window")
    parser.add_argument("--check", action="store_true", help="Check the fit during a headless walk")
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    parser.add_argument("--frames", type=int, help="Run at 60 Hz for a fixed number of frames")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("expected a positive frame count")
    if args.check and args.frames is not None and args.frames <= int(60*WALK_START):
        parser.error("--check needs at least one walking frame")
    if args.headless or args.check:
        headless(args.frames or 150, args.adapter, args.validation, args.check)
        return

    flags = {"flags": direct.WindowCreateFlags.ENABLE_VALIDATION} if args.validation else {}
    window = direct.Window(title="Hotfish | Poncho and rope belt", width=1000, height=850, adapter=args.adapter, **flags)
    outfit = Outfit(window)
    renderer, walk, update, nodes = scene_graph(window, outfit)
    orbit = pyscene.OrbitControl(renderer, dist(EYE, TARGET))
    sample = walk.fixed_step_sampler(DT)
    tick = shown = 0
    last, remainder = perf_counter(), 0.
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            orbit.update()
            local_view = renderer.view()
            now = perf_counter()
            elapsed = 1/60 if args.frames or not shown else now-last
            last = now
            remainder = min(remainder + elapsed, MAX_STEPS*DT)
            steps = int(remainder/DT)
            remainder -= steps*DT
            with direct.DrawScope(window) as frame:
                if steps:
                    outfit.advance(frame, sample, tick, steps)
                    tick += steps
                    outfit.shade.record(frame)
                    update.record(frame)
                draw_walk(frame, renderer, local_view, walk, nodes, max(0., tick*DT-WALK_START))
            renderer.camera(local_view)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
