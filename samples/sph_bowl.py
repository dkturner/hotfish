# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Smoothed particle hydrodynamics in a glass bowl.

Drag to orbit, Space to pause, R to release the tilted pool again, D to
toggle diffraction. Run --headless --frames 30 --output bowl.ppm to capture
the same shader without a window, or omit --output to time just the solver.
"""

import argparse
import math
import struct
from array import array
from pathlib import Path
from time import perf_counter

from hotfish import direct, int32, physics, tensor, uint32
from hotfish.pyscene import ShaderGraph


# Unit inner radius, z up. Density is relative to the rest density of water.
SPACING = .075
VISCOSITY = .018
SUBSTEPS = 8
H = 2 * SPACING
DT = 1 / (60 * SUBSTEPS)
MASS = SPACING**3
GRID = 65
LIGHT_RAYS = 384  # Per side of the incident beam
LIGHT_MAP = 256


def poly6(pair):
    w = 1 - pair.squared_distance / (H*H)
    return w*w*w


def wall_density(x):
    # Integrate poly6 over the exterior half-space at the closest wall point.
    t = tensor.minimum(1, tensor.maximum(0, (1 - tensor.norm(x, axis=1)) / H))
    u = t*t
    return .5 - (315/256) * t * (1 + u*(-4/3 + u*(6/5 + u*(-4/7 + u/9))))


def interaction(pair, rho, velocity):
    # Linear equation of state, sound speed 12. Clamp tensile pressure in air.
    def pressure(r):
        return 144 * tensor.maximum(r - 1, 0) / (r*r)

    a, b = rho[pair.i], rho[pair.j]
    distance = pair.distance
    direction = pair.delta / tensor.maximum(distance, 1e-8)[:, :, None]
    s = 1 - distance / H
    # Spiky pressure gradient and viscosity Laplacian share one traversal.
    pressure_force = ((pressure(a) + pressure(b))*s)[:, :, None] * direction
    drag = (VISCOSITY / (H*a*b))[:, :, None] * pair.relative(velocity)
    scale = tensor.where(distance > 1e-5*H, (45*MASS**2 / (math.pi*H**4))*s, 0.)
    return scale[:, :, None] * (pressure_force - drag)


def bowl_contact(x, v):
    # Slip along the wall, removing only the outward component on impact.
    radius = 1 - .5*SPACING
    distance = tensor.norm(x, axis=1)
    normal = x / tensor.maximum(distance[:, None], 1e-8)
    outward = tensor.maximum(tensor.sum(v * normal, axis=1), 0)
    hit = distance[:, None] > radius
    return tensor.where(hit, radius * normal, x), tensor.where(hit, v - outward[:, None] * normal, v)


class Pool:
    def __init__(self, device):
        n = int(1 / SPACING)
        coordinates = [i * SPACING for i in range(-n, n+1)]
        initial = [(x, y, z) for z in coordinates for y in coordinates for x in coordinates
                   if z < .44*x - .15 and x*x + y*y + z*z < (1 - .5*SPACING)**2]
        self.fluid = physics.Particles(device, initial, mass=MASS, radius=.5*SPACING,
                                       host_visible=device.window() is None)
        fluid = self.fluid
        self.count = fluid.count
        self.density = tensor.Tensor(device, (self.count,))
        self.density.view.buffer.set_data(0, array("f", [1]) * self.count)

        graph = tensor.StreamGraph(device)
        neighbours = fluid.index(H, query_radius=1.15*H, cache_capacity=72).query(graph)
        # The index excludes self. Add W(0) explicitly and compensate at the glass.
        weights = neighbours.sum(poly6)
        rho = 315*MASS/(64*math.pi*H**3) * (1 + graph.input(weights))
        graph.output(rho + wall_density(graph.input(fluid.positions)), self.density)
        forces = neighbours.sum(interaction, self.density, fluid.velocities)
        gravity = tensor.stack([tensor.Expr(0.), tensor.Expr(0.), tensor.Expr(-9.81)])
        fluid.integrate(graph, graph.input(forces) + MASS * gravity, DT, project=bowl_contact)
        self.step = graph.compile()

    def reset(self):
        self.fluid.reset()
        self.density.view.buffer.set_data(0, array("f", [1]) * self.count)


# Grid storage is z, y, x with the channels of each sample adjacent.
VOXEL = 2 / (GRID-1)
SCALE = 65536.
OUTER = 1.048
RIM = .27
GLASS = 1.51
SURFACE = .48
EPS = .0002
MAP_WIDTH = 3.6
CAMERA = struct.Struct("=5f")


def clear(target):
    g = ShaderGraph.compute(math.prod(target.view.shape))
    g.storage(target, "write")[g.x] = 0
    return g


def splat(pool, total):
    """Deposit particle mass using fixed point additions, including isolated drops."""
    g = ShaderGraph.compute(pool.count)
    x = g.storage(pool.fluid.positions)
    rho = g.storage(pool.density)
    volume = g.storage(total, "update")
    i = 3*g.x
    p = (g.vec3(x[i], x[i+1], x[i+2]) + 1) / VOXEL
    r = g.mix(SPACING, 1.35*H, g.smoothstep(.35, .6, rho[g.x]))
    lo = g.max(g.ceil(p - r/VOXEL), 0)
    hi = g.min(p + r/VOXEL, GRID-1)
    coeff = SCALE*MASS*315 / (64*math.pi*r*r*r)

    def deposit(x, y, z):
        d = (g.vec3(g.float(x), g.float(y), g.float(z)) - p) * (VOXEL/r)
        w = 1 - g.dot(d, d)
        with g.when(w > 0):
            volume.atomic_add(x + GRID*(y + GRID*z), g.int(g.round(coeff*w*w*w)))

    def row(y, z):
        g.for_range(g.int(lo.x), g.int(hi.x)+1, lambda x: deposit(x, y, z))

    def plane(z):
        g.for_range(g.int(lo.y), g.int(hi.y)+1, lambda y: row(y, z))

    g.for_range(g.int(lo.z), g.int(hi.z)+1, plane)
    return g


def gradient(total, field):
    g = ShaderGraph.compute((GRID, GRID, GRID), (4, 4, 4))
    volume, output = g.storage(total), g.storage(field, "write")
    i = g.x + GRID*(g.y + GRID*g.z)

    def density(j):
        return g.float(volume[j]) / SCALE

    for axis, coord in enumerate((g.x, g.y, g.z)):
        stride = GRID**axis
        lo = g.select(coord > 0, i-stride, i)
        hi = g.select(coord < GRID-1, i+stride, i)
        output[4*i+axis] = (density(hi) - density(lo)) / (2*VOXEL)
    output[4*i+3] = density(i)
    return g


def receiver(p, d):
    return p.xy - d.xy * ((p.z+OUTER)/d.z)


def texel(q):
    return (q/MAP_WIDTH + .5)*LIGHT_MAP - .5


def on_map(uv):
    return (uv.x >= 0) & (uv.y >= 0) & (uv.x < LIGHT_MAP-1) & (uv.y < LIGHT_MAP-1)


def address(g, uv):
    return g.int(uv.x) + LIGHT_MAP*g.int(uv.y)


def studio(g, flux, p, d):
    """A tiled worktop and strip lights reveal the ray deflection."""
    smooth = g.smoothstep
    light = g.mix((.022, .045, .075), (.50, .69, .77), smooth(.1, .95, d.z))
    light += (3.2, 3., 2.8) * smooth(.85, .94, abs(d.x)) * smooth(.1, .18, d.z)
    light += 3 * smooth(.94, .98, d.z)
    light += (.48, .53, .56) * smooth(.76, .85, d.y) * (1-smooth(.23, .38, abs(d.x+.28))) * smooth(.12, .2, d.z)
    light += (2.8, 3.1, 3.3) * smooth(.65, .8, d.y) * (1-smooth(.015, .065, abs(d.z-.49)))

    def worktop():
        q = receiver(p, d)
        uv = g.vec2(.94*q.x - .342*q.y, .342*q.x + .94*q.y) / .47
        edge = abs(g.fract(uv)-.5)
        tile = g.mod(g.floor(uv.x)+g.floor(uv.y), 2)
        color = g.mix((.57, .49, .405), (.17, .24, .26), tile)
        color *= 1 - .35*smooth(.484, .499, g.max(edge.x, edge.y))
        color *= .08 + .92*smooth(.04, 1.35, g.length(q-(.25, -.1)))
        at = texel(q)

        def caustic():
            i = address(g, at)
            t = g.fract(at)
            a = g.mix(g.float(flux[i]), g.float(flux[i+1]), t.x)
            b = g.mix(g.float(flux[i+LIGHT_MAP]), g.float(flux[i+LIGHT_MAP+1]), t.x)
            return g.mix(a, b, t.y) / SCALE

        focus = g.branch(on_map(at), caustic, lambda: 0.)
        bounce = g.mix((.14, .19, .22), (.28, .34, .35), tile)
        color += bounce * focus / (1 + .24*focus)
        color *= .32 + .68*g.exp(-.15*g.dot(q, q))
        return g.mix(light, color, smooth(.01, .42, -d.z))

    return g.branch(d.z >= -.001, lambda: light, worktop)


def water(rho):
    return 1.333 + .04*(rho-1)


def transport(g, field, p, d, right, flux=None, diffraction=None):
    """Follow the same glass, air and graded water interfaces for both passes."""
    volume = g.field(field, bounds=((-1, -1, -1), (1, 1, 1)))

    def lookup(point):
        # Continue the fluid to the wall where the kernel loses support.
        return volume.sample(point * g.min(1, .94/g.max(.001, g.length(point))))

    def interface(p, d, n, before, after, color, weight):
        n = g.select(g.dot(n, d) > 0, -n, n)
        t = g.refract(d, n, before/after)
        r = g.reflect(d, n)

        def transmit():
            f = g.fresnel(-g.dot(n, d), before, after)
            reflected = color
            if flux is not None:
                reflected += weight*f*studio(g, flux, p, r)
            return t, reflected, weight*(1-f)

        # Total internal reflection keeps all remaining energy.
        return g.branch(g.dot(t, t) == 0, lambda: (r, color, weight), transmit)

    def advance(state):
        p, d, color, weight, column, curvature = state
        radius2, along = g.dot(p, p), g.dot(p, d)

        def shell():
            # The nearest boundary is the inside wall, outside wall or annular lip.
            c = radius2 - along*along
            dist = g.select((c < 1) & (along < 0), -along - g.sqrt(g.max(0, 1-c)),
                            -along + g.sqrt(g.max(0, OUTER**2-c)))
            cap = g.select(abs(d.z) > 1e-7, (RIM-p.z)/d.z, -1.)
            lip = (cap > 0) & (cap < dist)
            q = p + g.select(lip, cap, dist)*d
            n = g.select(lip, (0, 0, 1), g.normalize(q))
            before = g.select(p.z < RIM, GLASS, 1.)
            beyond = q + EPS*d
            r2 = g.dot(beyond, beyond)

            def interior():
                rho = lookup(q).w
                return g.select(rho >= SURFACE, water(rho), 1.)

            after = g.branch(r2 < 1, interior, lambda: g.select((r2 < OUTER**2) & (beyond.z < RIM), GLASS, 1.))
            ray, rgb, energy = g.branch(before != after,
                                         lambda: interface(q, d, n, before, after, color, weight),
                                         lambda: (d, color, weight))
            return q + EPS*ray, ray, rgb, energy, column, curvature

        def interior():
            a = lookup(p)
            wet = a.w >= SURFACE
            wall = g.sqrt(along*along + 1-radius2) - along
            step = g.min(VOXEL, wall)
            end = lookup(p + step*d)
            crossing = wet != (end.w >= SURFACE)

            def refine():
                def bisect(bounds):
                    lo, hi = bounds
                    mid = .5*(lo+hi)
                    same = (lookup(p+mid*d).w >= SURFACE) == wet
                    return g.select(same, mid, lo), g.select(same, hi, mid)

                lo, hi = g.iterate((0., step), bisect, max_iterations=9)
                return .5*(lo+hi)

            ds = g.branch(crossing, refine, lambda: step)
            mass = column + g.select(wet, ds*.5*(a.w + g.select(crossing, SURFACE, end.w)), 0.)
            phase = curvature
            if diffraction is not None:
                def bend():
                    offset = VOXEL*right
                    return curvature + ds*(.5*(lookup(p+offset).w + lookup(p-offset).w) - a.w)
                phase = g.branch(wet & (diffraction > 0), bend, lambda: curvature)
            q = p + ds*d

            def surface():
                n = g.normalize(lookup(q).xyz)
                before = g.select(wet, water(SURFACE), 1.)
                after = g.select(wet, 1., water(SURFACE))
                ray, rgb, energy = interface(q, d, n, before, after, color, weight)
                return q + EPS*g.select(g.dot(n, ray) > 0, n, -n), ray, rgb, energy

            def boundary():
                before = g.select(wet, water(end.w), 1.)
                after = g.select(q.z < RIM, GLASS, 1.)
                ray, rgb, energy = g.branch(before != after,
                    lambda: interface(q, d, g.normalize(q), before, after, color, weight),
                    lambda: (d, color, weight))
                return q + EPS*ray, ray, rgb, energy

            def graded():
                ray = g.select(wet, g.normalize(water(a.w)*d + .04*ds*a.xyz), d)
                return q, ray, color, weight

            result = g.branch(crossing, surface, lambda: g.branch(ds == wall, boundary, graded))
            return (*result, mass, phase)

        return g.branch(radius2 >= 1, shell, interior)

    black = g.constant((0., 0., 0.))
    b = g.dot(p, d)
    disc = b*b - g.dot(p, p) + OUTER**2

    def enter():
        q = p + (-b - g.sqrt(disc))*d
        ray, color, weight = g.branch(q.z < RIM,
            lambda: interface(q, d, g.normalize(q), 1., GLASS, black, 1.),
            lambda: (d, black, 1.))
        return g.iterate((q + EPS*ray, ray, color, weight, 0., 0.), advance,
                         lambda state: g.dot(state[0], state[0]) < OUTER**2, max_iterations=180)

    return g.branch(disc > 0, enter, lambda: (p, d, black, 1., 0., 0.))


def caustics(field, flux):
    """Splat transmitted beam energy into the worktop's light map."""
    g = ShaderGraph.compute((LIGHT_RAYS, LIGHT_RAYS), (8, 8))
    output = g.storage(flux, "update")
    uv = (g.vec2(g.float(g.x), g.float(g.y)) + .5)/LIGHT_RAYS
    radius = g.length(uv-.5)
    with g.when(radius < .5):
        d = g.normalize((.44, -.18, -1.))
        u = g.normalize(g.cross(d, (0, 1, 0)))
        v = g.cross(d, u)
        p = 2*OUTER*((uv.x-.5)*u + (uv.y-.5)*v - d)
        p, d, _, energy, column, _ = transport(g, field, p, d, u)
        with g.when((d.z < -.001) & (g.dot(p, p) >= OUTER**2)):
            at = texel(receiver(p, d))
            with g.when(on_map(at)):
                energy *= 1 - g.smoothstep(.38, .5, radius)
                ratio = 2*OUTER/LIGHT_RAYS * LIGHT_MAP/MAP_WIDTH
                energy *= SCALE*ratio**2 * g.exp(-.08*column)
                t = g.fract(at)
                i = address(g, at)
                for y, wy in enumerate((1-t.y, t.y)):
                    for x, wx in enumerate((1-t.x, t.x)):
                        output.atomic_add(i+x+LIGHT_MAP*y, g.uint(g.round(energy*wx*wy)))
    return g


def camera_shader(field, flux, pixels=None):
    """Share the camera graph between a full-screen draw and headless capture."""
    if pixels is None:
        g = ShaderGraph.fullscreen()
        pixel = g.pixel
    else:
        height, width = pixels.view.shape
        g = ShaderGraph.compute((width, height), (8, 8))
        pixel = g.vec2(g.float(g.x), g.float(g.y)) + .5
    size = g.uniform(2)
    yaw, pitch, diffraction = g.uniform(), g.uniform(), g.uniform()
    right = g.vec3(g.cos(yaw), g.sin(yaw), 0)
    view = g.vec3(g.vec2(-right.y, right.x)*g.cos(pitch), -g.sin(pitch))
    p = (0, 0, -.32) - 4.2*view
    uv = (pixel - .5*size) / g.min(size.y, size.x*.74)
    d = g.normalize(view + .53*(uv.x*right - uv.y*g.cross(right, view)))
    light = g.storage(flux)
    p, d, color, weight, column, curvature = transport(g, field, p, d, right, light, diffraction)
    background = studio(g, light, p, d)

    def diffract():
        # Thin phase screen with equal power sent to orders +1 and -1.
        wavelengths = (.00065, .00055, .00045)
        power = (2/9)*(1-g.cos(2*math.pi*.04*curvature/wavelengths))
        channels = []
        for i, wavelength in enumerate(wavelengths):
            delta = right * wavelength/(3*VOXEL)
            sides = studio(g, light, p, g.normalize(d+delta))[i] + studio(g, light, p, g.normalize(d-delta))[i]
            channels.append(background[i] + power[i]*(sides-2*background[i]))
        return g.vec3(*channels)

    background = g.branch((diffraction > 0) & (column > 0), diffract, lambda: background)
    background *= g.exp(-column*(.23, .055, .035))
    rgb = color + weight*(background + column*(.001, .04, .06))
    if pixels is None:
        g.fragment(g.vec4(rgb, 1))
    else:
        output = g.storage(pixels, "write")
        output[g.x + g.y*width] = g.pack_unorm4x8(g.vec4(g.pow(rgb, 1/2.2), 1))
    return g


class Bowl:
    def __init__(self, device, pool):
        self.yaw, self.pitch = .21, .465
        self.diffraction = True
        total = tensor.Tensor(device, (GRID, GRID, GRID), dtype=int32)
        self.field = tensor.Tensor(device, (GRID, GRID, GRID, 4))
        self.flux = tensor.Tensor(device, (LIGHT_MAP, LIGHT_MAP), dtype=uint32)
        self.volume = tensor.Sequence()
        for graph in (clear(total), splat(pool, total), gradient(total, self.field),
                      clear(self.flux), caustics(self.field, self.flux)):
            graph.compile(device).append(self.volume)

    def camera(self, width, height):
        return CAMERA.pack(width, height, self.yaw, self.pitch, self.diffraction)

    def capture(self, device, path):
        width, height = 800, 540
        pixels = tensor.Tensor(device, (height, width), host_visible=True, dtype=uint32)
        trace = camera_shader(self.field, self.flux, pixels).compile(device)
        self.volume.run(device)
        trace.run(device, self.camera(width, height))
        rgba = pixels.view.buffer.get_data()
        rgb = bytearray(width*height*3)
        for i in range(3):
            rgb[i::3] = rgba[i::4]
        path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)

    def attach(self, window):
        self.pipeline = camera_shader(self.field, self.flux).compile(window)

    def draw(self, frame):
        size = frame.framebuffer_size()
        self.pipeline.draw(frame, self.camera(size.width, size.height))


def headless(args):
    device = direct.Device(validation=args.validation)
    pool = Pool(device)
    frames = args.frames or 60
    start = perf_counter()
    for _ in range(frames):
        pool.step.run(device, SUBSTEPS)
    elapsed = perf_counter() - start
    positions, velocities = (list(struct.iter_unpack("=3f", t.view.buffer.get_data()))
                             for t in (pool.fluid.positions, pool.fluid.velocities))
    radius = 1 - .5 * SPACING
    if not all(math.hypot(*x) <= radius + 1e-5 and all(map(math.isfinite, v))
               for x, v in zip(positions, velocities)):
        raise RuntimeError("non-finite state or particle outside bowl")
    center = tuple(sum(row[i] for row in positions) / pool.count for i in range(3))
    speed = max(math.hypot(*v) for v in velocities)
    print(f"{pool.count} particles, {frames * SUBSTEPS} steps, {1000*elapsed/frames:.2f} ms/frame")
    print(f"Centre of mass {center[0]:+.4f} {center[1]:+.4f} {center[2]:+.4f}, peak speed {speed:.4f}")
    if args.output:
        Bowl(device, pool).capture(device, args.output)


def interactive(args):
    flags = direct.WindowCreateFlags
    window = direct.Window(title="Hotfish | Smoothed Particle Hydrodynamics", width=1080, height=720,
                           flags=flags.ENABLE_VALIDATION if args.validation else flags.DEFAULT)
    pool = Pool(window)
    bowl = Bowl(window, pool)
    bowl.attach(window)
    paused, drag = False, None
    shown, remainder = 0, 0.
    last = perf_counter()
    try:
        while not window.should_close() and (args.frames is None or shown < args.frames):
            window.poll_events()
            dirty = shown == 0
            for event in window.input_events():
                key = event.data
                if not isinstance(key, direct.KeyEvent) or key.action != direct.KeyAction.PRESS:
                    continue
                if key.key == direct.Key.SPACE:
                    paused = not paused
                elif key.key == direct.Key.R:
                    window.wait_idle()
                    pool.reset()
                    dirty = True
                elif key.key == direct.Key.D:
                    bowl.diffraction = not bowl.diffraction

            if window.mouse_buttons().left_pressed():
                mouse = window.mouse_position()
                if drag:
                    bowl.yaw -= .007 * (mouse.x - drag.x)
                    bowl.pitch = max(.04, min(1.45, bowl.pitch + .007 * (mouse.y - drag.y)))
                drag = mouse
            else:
                drag = None

            now = perf_counter()
            elapsed = 1/60 if args.frames else now - last
            last = now
            remainder = min(2*SUBSTEPS, remainder + elapsed * 60 * SUBSTEPS)
            steps = int(remainder)
            remainder -= steps
            with direct.DrawScope(window) as frame:
                if steps and not paused:
                    pool.step.record(frame, steps)
                    dirty = True
                if dirty:
                    bowl.volume.record(frame)
                bowl.draw(frame)
            shown += 1
    finally:
        window.wait_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Check the solver without a window")
    parser.add_argument("--frames", type=int, help="Run a fixed number of frames at 60 Hz (headless default 60)")
    parser.add_argument("--output", type=Path, help="Save the last headless frame as a binary PPM")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("expected a positive frame count")
    if args.output and not args.headless:
        parser.error("--output requires --headless")
    if args.headless:
        headless(args)
    else:
        interactive(args)


if __name__ == "__main__":
    main()
