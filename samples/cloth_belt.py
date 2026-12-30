# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Drape a B-spline poncho, pull the two ends of a reef knot and release the belt.

Drag to orbit. The cloth and the Cosserat rope share a single contact
index. The character follows the walk cycle once the belt is tied.
"""

import argparse
from itertools import chain
from math import cos, dist, isfinite, pi, sin
from time import perf_counter

from hotfish import direct, geom, physics, pyscene, tensor

from cloth_dat import CHARACTER, FIELDS, Walk, read_fields
from cloth import make_background
from cloth_ogc import upload
from cosserat_rods import rope_mesh

DT = 1 / 360
MAX_STEPS = 8
CENTER = (.028, -.044)
EYE, TARGET = (.62, -2.82, 1.34), (0, -.05, .99)
CLOTH_MASS = .002
RADIUS = .009
HOLD, RELEASE = .32, 1.10


def garment():
    """Two quadratic panels sharing controls along the shoulders, with a free neckline."""
    points, faces, panels, ids = [], [], [], []
    width, length = 16, 23
    flat = geom.BSplineSurface.rectangle(1, 1, spans=(width-1, length-1), degree=2)
    for back in (False, True):
        start = len(ids)
        for j in range(length+1):
            row = length-j if back else j
            for i in range(width+1):
                u = 2*i/width-1
                if row < 18:
                    z = .76 + .04*row
                    wrap = min(1., (1.48-z)/.20)
                    flare = max(0., (1.18-z)/.42)
                    x = (1-wrap)*.30*u + wrap*(.224+.11*flare)*sin(1.28*u)
                    depth = (1-wrap)*.205 + wrap*(.180+.14*flare)*cos(1.28*u)
                else:
                    # Shorten the arc towards each sleeve and stop short of the neck.
                    neck = max(0., 1-(u/.5)**2)
                    angle = (row-18)/(length-18)*(pi/2-.66*neck)
                    x = .30*u
                    depth = (.205-.040*abs(u))*cos(angle)
                    z = 1.48+(.263-.120*abs(u))*sin(angle)
                if back and j == 0 and abs(u) >= .5:
                    ids.append(ids[start-width-1+i])
                else:
                    ids.append(len(points))
                    points.append((CENTER[0]+x, CENTER[1]+(depth if back else -depth), z))
                if i and j:
                    a, b, c, d = ids[-width-3], ids[-width-2], ids[-1], ids[-2]
                    faces.extend(((a, b, c), (a, c, d)))
        panels.append(geom.BSplineSurface([points[k] for k in ids[start:]],
                                          flat.knots_u, flat.knots_v, flat.degree))
    return points, faces, panels, ids


def sample_panels(device, panels, controls):
    """Sample positions and analytic normals independently of the contact grid."""
    w, h = 45, 72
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
    x = graph.input(controls)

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
            (-.068, 0, -.033), (-.14, .016, -.065), (-.205, .026, -.21)]
    right = [(.125, -.025, .03), (.091, .034, .018), (.02, .034, .014),
             (.0, .0, .014), (-.015, -.030, .014), (-.034, -.032, .05),
             (-.043, 0, .067), (-.052, .032, .051), (-.055, .034, 0),
             (-.052, .032, -.051), (-.043, 0, -.067), (-.034, -.032, -.05),
             (-.015, -.030, -.014), (0, 0, -.014), (.02, .034, -.014),
             (.088, .034, -.02), (.15, .045, -.10), (.175, .045, -.26)]
    curve = list(reversed(left))
    gap = .475
    for i in range(1, 50):
        a = gap + (2*pi-2*gap)*i/50
        curve.append((-.273*sin(a), .233*cos(a)-.233, .03))
    curve.extend(right)
    points, tight, on_waist = [], [], []
    for i, (a, b) in enumerate(zip(curve, curve[1:])):
        steps = max(1, round(dist(a, b)/.030))
        for k in range(steps):
            x, d, z = (x+(y-x)*k/steps for x, y in zip(a, b))
            points.append((x, d, z))
            # The relaxed belt has a shorter waistband. Support it against
            # gravity while the hands draw both ends through the bights.
            waist = len(left)-1 <= i < len(left)+49
            if waist:
                tight.append((.61*x, .62*(d+.233)-.233, z))
            else:
                tight.append((.71*x, .8*d-.075, .82*z))
            on_waist.append(waist)
    points.append(curve[-1])
    tight.append((.71*curve[-1][0], .8*curve[-1][1]-.075, .82*curve[-1][2]))
    on_waist.append(False)

    def world(coords):
        return [(CENTER[0]+x, CENTER[1]-.233-depth, 1.238+z) for x, depth, z in coords]

    return world(points), world(tight), on_waist


class Outfit:
    def __init__(self, device):
        cloth, self.faces, panels, mapping = garment()
        rope, tight, waist = belt()
        self.waist = waist
        points = cloth + rope
        nc, nr, n = len(cloth), len(rope), len(points)
        self.nc = nc
        shape = (n, 3)
        self.segments = [(i, i+1) for i in range(nc, n-1)]
        start = upload(device, shape, chain.from_iterable(points))
        self.positions = upload(device, shape, chain.from_iterable(points))
        self.velocity = upload(device, shape, [0.]*(3*n))
        current, trial, projected = (tensor.Tensor(device, shape) for _ in range(3))
        self.projected = projected
        self.current = current
        self.clock = upload(device, (1,), [0.])
        surface = physics.Surface(device, points, self.faces, segments=self.segments)
        index = surface.index(current, radius=.0165, query_radius=.046)
        self.index = index
        self.rods = physics.Rods(device, tight, stretch=85., bend=.00015, density=.035)
        self.rods.set_pose(rope)
        self.controls = tensor.Tensor(device, (2, len(mapping)//2, 3))
        panel_ids = upload(device, (len(mapping),), mapping, "I")
        cloth_ids = upload(device, (nc,), range(nc), "I")
        rope_ids = upload(device, (nr,), range(nc, n), "I")
        model = physics.Model()
        material = physics.FabricMaterial(area_density=.32, warp_stiffness=600, weft_stiffness=850,
                                          shear_stiffness=105, bending_stiffness=.00045, damping=.003)
        # A soft attachment on the shoulder line keeps the collar centred.
        # Fade it to zero at the sleeves and leave the neckline loose.
        anchors, weights = [], []
        for side, panel in enumerate(panels):
            body = model.add_shell(panel, material)
            model.pin_edge(body, "v_min" if side else "v_max", stiffness=18., damping=.012)
            w = panel.shape[0]
            for x, y, z in (panel.control_points[:w] if side else panel.control_points[-w:]):
                u = abs(x-CENTER[0])/.30
                anchors.append((x, y, z-.047))
                weights.append(.55*max(0., 1-abs(u-.5)/.5))
        rest = upload(device, (len(anchors), 3), chain.from_iterable(anchors))
        pins = upload(device, (len(weights),), weights)
        multiplicity = [0.]*nc
        for i in mapping:
            multiplicity[i] += 1
        counts = upload(device, (nc, 1), multiplicity)
        target = tensor.Tensor(device, (nc, 3))
        rope_target = tensor.Tensor(device, (nr, 3))
        rope_blocks = tensor.Tensor(device, (nr, 3, 3))
        rope_step = self.rods.position_sweep(rope_target, DT, blocks=rope_blocks)
        rotate = self.rods.orientation_sweep()
        basis = upload(device, (3, 3), [1, 0, 0, 0, 1, 0, 0, 0, 1])
        controls = [(0., 0., 0.)]*nc + [(.025, .025, .08) if w else (0., 0., 0.) for w in waist]
        controls[nc] = controls[-1] = (.35, .35, .35)
        grip = upload(device, shape, chain.from_iterable(controls))
        strand = upload(device, (n, 1), [0.]*nc + [1.]*nr)
        offsets = [(0., 0., 0.)]*nc + [tuple(y-x for x, y in zip(a, b)) for a, b in zip(rope, tight)]
        offsets[nc], offsets[-1] = (-.100, .055, .227), (.120, .066, .27)
        pull = upload(device, shape, chain.from_iterable(offsets))

        graph = tensor.StreamGraph(device)
        x, v = graph.input(self.positions), graph.input(self.velocity)
        # Match the hip translation interpolated between the four walk keys.
        cycles = tensor.maximum(0., graph.input(self.clock)+DT-RELEASE)/Walk.PERIOD
        phase = 4*(cycles-tensor.floor(cycles))
        stride = abs(phase-2)-1
        shift = CENTER[0]*(stride-1)*graph.input(basis)[0] + .035*(1-abs(stride))*graph.input(basis)[2]
        targets = graph.input(rest) + shift
        # Average the two shell predictions at each shared shoulder control.
        ids = graph.input(panel_ids)
        state = (x[ids][:, None, :], .955*v[ids][:, None, :])
        predicted = model.fabric_step(state, DT, weights=graph.input(pins), targets=targets).deformable_position[:, 0, :]
        graph.output(tensor.scatter_sum(ids, predicted, nc)/graph.input(counts), target)
        rows = graph.input(rope_ids)
        goal = x[rows] + DT*(.985*v[rows] - 9.81*DT*graph.input(basis)[2])
        graph.output(x, current)
        graph.output(goal, rope_target)
        graph.output(graph.input(self.clock)+DT, self.clock)

        def hold(g, proposed):
            # Fade the full grip to light waist support and a pull on the tips.
            # At release all weights drop to zero, including the waist.
            time = g.input(self.clock)
            u = tensor.maximum(0., tensor.minimum(1., (time-HOLD)/(RELEASE-HOLD)))
            support = tensor.maximum(0., 1.-3*u)
            mask = (time < RELEASE)*tensor.maximum(support*g.input(strand), g.input(grip))
            handle = g.input(start) + (u*u*(3-2*u))*g.input(pull)
            return proposed + mask*(handle-proposed)

        graph.output(hold(graph, tensor.concat([graph.input(target), goal])), trial)
        graph.stage(index.truncate(trial))
        with graph.repeat(3) as step:
            step.stage(index.contacts(self.positions, DT, physics.NormalBarrier(1800), physics.Coulomb(.98, .006)))
            # Solve the shared contact blocks against the elastic prediction.
            rows = step.input(cloth_ids)
            p = step.input(current)[rows]
            inertia = physics.inertia_block(p, step.input(target))
            contact = physics.VertexBlock.unpack(step.input(index.blocks)[rows]/CLOTH_MASS)
            # Relax the simultaneous contact updates and limit each to 1.5 mm.
            delta = (inertia+contact).solve()
            response = p + .5*delta/tensor.maximum(1., tensor.norm(delta, axis=1)/.003)[:, None]
            rows = step.input(rope_ids)
            step.output(step.input(current)[rows], self.rods.positions)
            step.output(step.input(index.blocks)[rows], rope_blocks)
            step.stage(rope_step)
            joined = tensor.concat([response, step.input(self.rods.positions)])
            step.output(hold(step, joined), trial)
            step.stage(index.truncate(trial))
            step.output(step.input(current)[step.input(rope_ids)], self.rods.positions)
            step.stage(rotate)
        graph.output(x, projected)
        self.solve = graph.compile()

        # Apply the moving character correction through the same combined DAT
        # limiter, preserving the accepted part of the friction impulse.
        graph = tensor.StreamGraph(device)
        graph.stage(index.truncate(projected))
        old = graph.input(self.positions)
        before = graph.input(index.reference)
        after = graph.input(current)
        delta = graph.input(projected) - before
        reached = 1 - tensor.norm(after-graph.input(projected), axis=1) / tensor.maximum(tensor.norm(delta, axis=1), 1e-7)
        velocity = (before-old)/DT
        corrected = velocity + tensor.maximum(0., reached)[:, None]*(graph.input(self.velocity)-velocity)
        # Limit the speed fed back into the fabric after abrupt contact corrections.
        cloth_v = corrected[graph.input(cloth_ids)]
        cloth_v = cloth_v / tensor.maximum(1., tensor.norm(cloth_v, axis=1)/2.)[:, None]
        graph.output(tensor.concat([cloth_v, corrected[graph.input(rope_ids)]]), self.velocity)
        graph.output(after, self.positions)
        graph.output(after[graph.input(panel_ids)].reshape(2, -1, 3), self.controls)
        graph.output(after[graph.input(rope_ids)], self.rods.positions)
        self.finish = graph.compile()

        self.uv, self.triangles, self.cloth, self.normals, self.shade = sample_panels(device, panels, self.controls)

    def attach(self, device, fields):
        collection = physics.SDFCollection(device, fields, MAX_STEPS, region=((-1., -1., .2), (1., 1., 2.)))
        self.body = physics.SurfaceProjection(collection, self.faces, self.projected.view,
                                              self.velocity.view, self.current.view, segments=self.segments,
                                              clearance=.016, friction=.65, floor=.01)

    def advance(self, frame, sample, tick, steps):
        self.body.prepare(frame.frame_slot(), [sample(max(0, tick+i-round(RELEASE/DT))) for i in range(steps+1)])
        for i in range(steps):
            self.solve.record(frame)
            self.body.record(frame, i+1, DT)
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
    walk = Walk(device, rigs)
    outfit.attach(device, read_fields(FIELDS, rigs[0]))
    return renderer, walk, update, [renderer.drawable(i) for i in (background, person, cloth, rope)]


def headless(frames):
    device = direct.Device(graphics=True)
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
        if i+1 not in (int(60*HOLD), int(60*RELEASE)-1, frames):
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
        mixed = sum(min(row) < outfit.nc <= max(row) for row in rows)
        seconds = (i+1)/60
        phase = "hold" if seconds < HOLD else "pull" if seconds < RELEASE else "free"
        print(f"{seconds:.2f} s · {phase} · end span {dist(rope[:3], rope[-3:]):.3f} m · "
              f"waist height {sum(waist)/len(waist):.3f} m · {mixed} cloth–rope contacts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Report contact and belt motion without a window")
    parser.add_argument("--frames", type=int, help="Run at 60 Hz for a fixed number of frames")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("expected a positive frame count")
    if args.headless:
        headless(args.frames or 150)
        return

    window = direct.Window(title="Hotfish · Poncho and rope belt", width=1000, height=850)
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
                walk.record(frame, max(0., tick*DT-RELEASE))
                for node in nodes:
                    node.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


if __name__ == "__main__":
    main()
