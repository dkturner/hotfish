# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Toss a jelly cube across a glass box. Drag to orbit, Space pauses and R repeats the toss."""

import argparse
from math import dist, isclose, isfinite, radians
from struct import iter_unpack
from time import perf_counter

from hotfish import direct, geom, linalg, physics, pyscene

SIDE = .1
SUBSTEPS = 16  # per 1/60 second of simulated time
DT = 1 / (60*SUBSTEPS)
# Interior half-widths, rim height and pane thickness in metres.
X, Y, HEIGHT, GLASS = .14, .125, .18, .005
TILT = linalg.rotation_from_axis_angle(linalg.Vec3f(1., -.55, .28), radians(34))
VELOCITY = (-1.5, -.3, -.2)  # m/s
SPIN = (5., -2., -1.)  # rad/s


def panes(thickness=GLASS):
    """Pane sizes and centres. The interior of the bottom pane lies at z = 0."""
    yield (2*(X+thickness), 2*(Y+thickness), thickness), (0., 0., -thickness/2)
    for sign in (-1, 1):
        yield (thickness, 2*Y, HEIGHT), (sign*(X+thickness/2), 0., HEIGHT/2)
        yield (2*(X+thickness), thickness, HEIGHT), (0., sign*(Y+thickness/2), HEIGHT/2)


def rounded_cube(steps=16):
    """A smooth render surface independent of the simulation grid."""
    nodes, faces = {}, []
    for axis in range(3):
        for side in (0, steps):
            def vertex(i, j):
                key = [0]*3
                key[axis], key[(axis+1)%3], key[(axis+2)%3] = side, i, j
                return nodes.setdefault(tuple(key), len(nodes))

            for i in range(steps):
                for j in range(steps):
                    a, b = vertex(i,j), vertex(i+1,j)
                    c, d = vertex(i+1,j+1), vertex(i,j+1)
                    if not side:
                        b, d = d, b
                    faces.extend(((a,b,c), (a,c,d)))
    points = []
    for key in nodes:
        p = [SIDE*(i/steps-.5) for i in key]
        core = [max(-.037, min(.037, x)) for x in p]
        scale = .013/dist(p, core)
        points.append(tuple(y+scale*(x-y) for x, y in zip(p, core)))
    return geom.TriangleMesh(points, faces)


def launch(mesh, world, body):
    """Add translation and spin about the cube centre in world coordinates."""
    vx, vy, vz = VELOCITY
    wx, wy, wz = SPIN
    velocities = []
    for point in mesh.vertices:
        x, y, z, _ = TILT * linalg.Vec4f(*point, 0.)
        velocities.append((vx + wy*z - wz*y, vy + wz*x - wx*z, vz + wx*y - wy*x))
    world.set_vertex_velocities(body, velocities)


def simulation(device, cells=2, young=6500., damping=.001, multi=False):
    model = physics.Model()
    # Back the glass with thick colliders so fast impacts stay on the inside.
    # Only the outer faces move. The interior and open rim match the render mesh.
    model.add_static(physics.Plane(), contact=physics.ContactMaterial(friction=.25))
    for size, center in panes(thickness=SIDE):
        if center[2] > 0:
            model.add_static(physics.Box(size), position=center, contact=physics.ContactMaterial(friction=.2))
    mesh = physics.TetrahedralMesh.box((SIDE,)*3, (cells,)*3, origin=(-SIDE/2,)*3)
    material = physics.ElasticMaterial(law=physics.ElasticLaw.STABLE_NEO_HOOKEAN,
                                       young_modulus=young, poisson_ratio=.42, damping=damping)
    pose = physics.Pose((.040, .035, .185), tuple(linalg.quaternion_from_rotation(TILT)))
    body = mesh.add_to(model, material=material, pose=pose)
    world = model.compile(device, physics.AVBD(continuous=True, multi_workgroup=multi))
    launch(mesh, world, body)
    return mesh, world, body


def headless(device, mesh, world, body, frames, check=False):
    view = world.positions(body)
    lowest, shortest, minimum_j = 1., float("inf"), 1.
    wall_depth = -float("inf")
    start = perf_counter()
    for frame in range(frames):
        world.step(1/60, substeps=SUBSTEPS)
        points = list(iter_unpack("=fff", view.buffer.get_data(view.offset, view.byte_size)))
        if not all(isfinite(value) for point in points for value in point):
            raise ArithmeticError(f"non-finite position at frame {frame}")
        z = [p[2] for p in points]
        for x, y, height in points:
            if height <= HEIGHT:
                wall_depth = max(wall_depth, abs(x)-X, abs(y)-Y)
        ratios = list(mesh.volume_ratios(points))
        if not all(isfinite(j) and j > 0 for j in ratios):
            raise ArithmeticError(f"invalid element at frame {frame}")
        shortest = min(shortest, max(z)-min(z))
        minimum_j = min(minimum_j, min(ratios))
        lowest = min(lowest, min(z))
    elapsed = perf_counter()-start
    print(f"{len(mesh.tetrahedra)} tetrahedra, {frames} frames, {elapsed*1000/frames:.2f} ms/frame including readback")
    print(f"Minimum height {100*shortest:.2f} cm, final height {100*(max(z)-min(z)):.2f} cm, "
          f"minimum volume ratio {minimum_j:.3f}")
    print(f"Floor penetration {1000*max(0., -lowest):.3f} mm, wall penetration {1000*max(0., wall_depth):.3f} mm")
    if check:
        # Allow a few millimetres for solver and device variation during contact.
        if abs(lowest) > .003 or abs(wall_depth) > .003:
            raise ArithmeticError(f"Expected floor and wall contact, got z={lowest:g}, wall depth={wall_depth:g}")
        if minimum_j >= .95:
            raise ArithmeticError("Expected the jelly to compress on impact")


def glass_box(scene):
    """Tint the pane edges and reflect studio lights as the camera orbits."""
    graph = pyscene.ShaderGraph()
    position, normal, ray = graph.world_position(), graph.attribute("normal"), graph.camera_ray()

    def shade(g):
        p, n, d = g.vec3(position), g.vec3(normal), g.normalize(ray)
        grazing = g.fresnel(g.abs(g.dot(d, n)), 1., 1.5)
        reflected = g.reflect(d, n)
        band = g.abs(reflected.x + .3*reflected.z - .55)
        shine = 1-g.smoothstep(.018, .06, band)
        # The polished rim, vertical seams and foot are thicker in projection.
        corner = g.min(g.abs(p.x)-X, g.abs(p.y)-Y)
        seam = g.smoothstep(-.001, .0002, corner)
        rim = g.smoothstep(HEIGHT-.001, HEIGHT, p.z)
        foot = (1-g.smoothstep(0, .002, p.z))*(1-g.abs(n.z))
        edge = g.max(rim, g.max(seam, foot))
        tint = g.mix((.38,.72,.86), (.045,.33,.43), edge)
        bright = g.clamp(shine*.5+rim*g.abs(n.z)*.62+grazing, 0., 1.)
        color = g.mix(tint, (.89,.99,1.), bright)
        return g.vec4(color, g.clamp(.035+.3*bright+.48*edge, 0., .85))

    graph.fragment(graph.rgba(*graph.split(graph.subgraph(shade))), coverage="blended")
    material = scene.add_technique(graph).create_material()
    box = scene.add_parallel()
    for size, center in panes():
        points, normals, faces = [], [], []
        for axis in range(3):
            for sign in (-1, 1):
                a = len(points)
                for u, v in ((-1,-1), (1,-1), (1,1), (-1,1)):
                    corner = [0]*3
                    corner[axis], corner[(axis+1)%3], corner[(axis+2)%3] = sign, u, v*sign
                    points.append(tuple(o+c*s/2 for o, c, s in zip(center, corner, size)))
                    normals.append(tuple(sign if i == axis else 0 for i in range(3)))
                faces.extend(((a,a+1,a+2), (a,a+2,a+3)))
        pane = scene.add_triangle_mesh(points, faces, normals=normals)
        box.add(scene.add_apply().set(material).then(pane))
    return box


def ground(scene, mesh, positions):
    """A five-centimetre grid with a soft shadow that follows all eight corners as the cube turns."""
    graph = pyscene.ShaderGraph()
    corners = [i for i, p in enumerate(mesh.vertices) if all(isclose(abs(x), SIDE/2) for x in p)]
    point = graph.world_position()

    def shade(g):
        xy = g.vec3(point).xy
        source = g.storage(positions)
        points = [g.vec3(source[3*i], source[3*i+1], source[3*i+2]) for i in corners]
        center = sum(points)/8
        low = points[0].z
        for p in points[1:]:
            low = g.min(low, p.z)
        blur = g.clamp(low*12, 0, 1)
        half_size = sum(g.abs(p.xy-center.xy) for p in points)/8
        gap = g.abs(xy-center.xy)-half_size*.8
        shadow = 1-g.smoothstep(-.012, .021+.06*blur, g.max(gap.x, gap.y))
        radius = g.length(xy)
        line = g.abs(g.fract(xy/.05)-.5)
        grid = g.smoothstep(.481, .499, g.max(line.x, line.y))
        fade = g.smoothstep(.12, .5, radius)
        color = g.mix((.34,.43,.53), (.07,.11,.18), fade)
        return color*(1-.13*grid*(1-fade))*(1-shadow*(.80-.54*blur))

    graph.fragment(graph.rgba(*graph.split(graph.subgraph(shade))))
    floor = scene.add_triangle_mesh([(x, y, -GLASS-.0001) for x, y in ((-5,-5), (5,-5), (5,5), (-5,5))],
                                    [(0,1,2), (0,2,3)])
    return scene.add_apply().set(scene.add_technique(graph).create_material()).then(floor)


def create_scene(device, mesh, world, body, render_pass=None):
    surface = rounded_cube()
    positions, normals, update = mesh.bind_surface(device, world.positions(body), surface)
    scene = pyscene.Scene()
    node = scene.add_triangle_mesh(surface.positions, surface.triangles, normals=[(0,0,1)]*surface.num_vertices)
    jelly = scene.add_material("pbr").set_param("baseColorFactor", (.02, .56, .46, 1.))
    jelly.set_param("metallicFactor", .12).set_param("roughnessFactor", .19)
    background = scene.add_parallel()
    background.add(scene.add_horizon(scene.add_material("skybox").set_param("groundZ", -.01)))
    background.add(ground(scene, mesh, world.positions(body)))
    background.add(scene.add_light("Key", color=(1., .94, .85), intensity=3.4, direction=(.4, .45, -.8)))
    background.add(scene.add_light("Rim", color=(.7, .9, 1.), intensity=2.5, direction=(-.7, -.6, -.3)))
    background.add(scene.add_light("Bounce", color=(.6, .95, 1.), intensity=.75, direction=(.2, .6, .8)))
    background.add(glass_box(scene))
    builder = scene.add_renderer()
    sky = builder.add_drawable(background)
    cube = builder.add_drawable(scene.add_apply("Jelly").set(jelly).then(node))
    builder.bind_vertex_buffer(node, "position", positions.view)
    builder.bind_vertex_buffer(node, "normal", normals.view)
    renderer = builder.create(device, render_pass) if render_pass else builder.create(device)
    eye, target = (-.20, -.50, .425), (0., 0., .115)
    renderer.camera(eye, target)
    return renderer, renderer.drawable(sky), renderer.drawable(cube), update, dist(eye, target)


def display(window, mesh, world, body, frames):
    renderer, sky, cube, update, distance = create_scene(window, mesh, world, body)
    orbit = pyscene.OrbitControl(renderer, distance)
    shown, paused = 0, False
    last, remainder = perf_counter(), 0.
    while not window.should_close() and (frames is None or shown < frames):
        window.poll_events()
        orbit.update()
        for event in window.input_events():
            key = event.data
            if isinstance(key, direct.KeyEvent) and key.action == direct.KeyAction.PRESS:
                if key.key == direct.Key.SPACE:
                    paused = not paused
                elif key.key == direct.Key.R:
                    window.wait_idle()
                    world.reset()
                    launch(mesh, world, body)
                    remainder = 0.
        now = perf_counter()
        if not paused:
            remainder += 1/240 if frames else min((now-last)/4, 1/60)
        last = now
        steps = int(remainder/DT)
        remainder -= steps*DT
        with direct.DrawScope(window) as frame:
            if steps:
                world.record(frame, steps*DT, substeps=steps)
            update.record(frame)
            sky.draw(frame)
            cube.draw(frame)
        shown += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate the default toss headlessly, including both impacts")
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--cells", type=int, default=2, help="Simulation cells per axis")
    parser.add_argument("--young", type=float, default=6500., help="Young's modulus in Pa")
    parser.add_argument("--damping", type=float, default=.001, help="Shear relaxation time in seconds")
    parser.add_argument("--multi-workgroup", action="store_true")
    args = parser.parse_args()
    if args.cells < 1 or (args.frames is not None and args.frames < 1):
        parser.error("expected positive cell and frame counts")
    if args.headless or args.check:
        device = direct.Device(validation=args.check, adapter=args.adapter)
    else:
        device = direct.Window(title="Hotfish · Jelly cube", width=1100, height=760, adapter=args.adapter)
    try:
        scene = simulation(device, args.cells, args.young, args.damping, args.multi_workgroup)
        if args.headless or args.check:
            headless(device, *scene, args.frames or 60, args.check)
        else:
            display(device, *scene, args.frames)
    finally:
        device.wait_idle()


if __name__ == "__main__":
    main()
