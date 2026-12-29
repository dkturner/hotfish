# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Smoothed particle hydrodynamics in a glass bowl.

Drag to orbit, Space to pause, R to release the tilted pool again, D to
toggle diffraction. Run --headless --frames 30 --output bowl.ppm to capture
the same shader without a window, or omit --output to time just the solver.
Add --duck for the rubber duck, or --balls 16 for floating balls.
Use --density 2 for twice as many water particles per unit volume.
"""

import argparse
import math
import struct
from array import array
from itertools import product
from pathlib import Path
from time import perf_counter

from hotfish import direct, int32, physics, tensor, uint32
from hotfish.pyscene import ShaderGraph


# Unit inner radius, z up. Density is relative to the rest density of water.
BASE_SPACING = .075
VISCOSITY = .018
LIGHT_RAYS = 384  # Per side of the incident beam
LIGHT_MAP = 256
BALL_RADIUS = .085
DUCK_SCALE = 6


def half_space(t):
    # Integral of poly6 over the exterior half-space at a signed offset in [-1, 1].
    u = t*t
    return .5 - (315/256) * t * (1 + u*(-4/3 + u*(6/5 + u*(-4/7 + u/9))))


def pressure(r):
    # Linear equation of state, sound speed 12. Clamp tensile pressure in air.
    return 144 * tensor.maximum(r - 1, 0) / (r*r)


class Water:
    """SPH kernels and sampling parameters for one pool."""

    def __init__(self, density=1.):
        if not 1 <= density <= 8:
            raise ValueError("expected a particle density multiplier from 1 to 8")
        # Density counts samples per unit volume. Keep the same rest density,
        # kernel support in particle spacings and maximum travel per substep.
        scale = density**(1/3)
        self.spacing = BASE_SPACING / scale
        self.mass = self.spacing**3
        self.h = 2*self.spacing
        self.substeps = math.ceil(8*scale)
        self.dt = 1 / (60*self.substeps)
        self.grid = 2*math.ceil(32*scale) + 1
        self.splat_radius = 1.35*self.h

    def positions(self):
        n = int(1 / self.spacing)
        coordinates = [i*self.spacing for i in range(-n, n+1)]
        limit = (1 - .5*self.spacing)**2
        return [(x, y, z) for z in coordinates for y in coordinates for x in coordinates
                if z < .44*x - .15 and x*x + y*y + z*z < limit]

    def poly6(self, pair):
        w = 1 - pair.squared_distance / (self.h*self.h)
        return w*w*w

    def wall_density(self, distance):
        return half_space(tensor.minimum(1, tensor.maximum(0, distance / self.h)))

    def interaction(self, pair, rho, velocity):
        a, b = rho[pair.i], rho[pair.j]
        distance = pair.distance
        direction = pair.delta / tensor.maximum(distance, 1e-8)[:, :, None]
        s = 1 - distance / self.h
        # Spiky pressure gradient and viscosity Laplacian share one traversal.
        pressure_force = ((pressure(a) + pressure(b))*s)[:, :, None] * direction
        drag = (VISCOSITY / (self.h*a*b))[:, :, None] * pair.relative(velocity)
        scale = tensor.where(distance > 1e-5*self.h, (45*self.mass**2 / (math.pi*self.h**4))*s, 0.)
        return scale[:, :, None] * (pressure_force - drag)

    def boundary_force(self, contact, rho, velocity):
        # Differentiate the half-space density integral along the outward normal.
        t = tensor.minimum(1, tensor.maximum(0, contact.distance / self.h))
        weight = (1 - t*t)**4
        gradient = (315 / (256*self.h)) * weight
        relative = velocity - contact.velocity
        normal = 2 * pressure(rho) * gradient
        drag = (4*VISCOSITY / (self.h*self.h)) * weight
        return self.mass * (normal[:, :, None] * contact.normal - drag[:, :, None] * relative)


def glass_field():
    """Open shell with the same inner radius, thickness and rim as the shader."""
    from hotfish import geom

    h = (OUTER - 1) / 2
    # Pad the fixed collider for the widest water kernel.
    padding = 2*BASE_SPACING
    extent = math.ceil((OUTER + padding) / h) + 1
    top = math.ceil((RIM + padding) / h) + 1
    axis = [i*h for i in range(-extent, extent+1)]
    layers = axis[:extent+top+1]
    values = array("f")
    for z in layers:
        for y in axis:
            for x in axis:
                r = math.hypot(x, y, z)
                values.append(max(1-r, r-OUTER, z-RIM))
    return geom.SignedDistanceField((axis[0],)*3, (len(axis), len(axis), len(layers)), h, values)


class Duck:
    def __init__(self, model):
        from hotfish import geom, pyscene

        scene = pyscene.Scene()
        self.root = scene.load_blender(Path(__file__).with_name("duck.blend"))
        body = self.root.find("Duck  |  Body")
        mesh = body.actions[0].geometry().edit().scale((DUCK_SCALE,)*3).finish().to_triangle_mesh()
        self.field = geom.SignedDistanceField.from_mesh(mesh, BASE_SPACING/3, padding=2*BASE_SPACING)
        # Approximate the hollow toy with a light shell and a weighted base.
        mass = .36 * mesh.signed_volume()
        props = physics.MassProperties.from_mesh(mesh, mass)
        cx, cy, cz = props.center
        props = physics.MassProperties(mass, props.inertia, (cx, cy, .5*cz), props.inertia_products)
        self.body = model.add_rigid(physics.SDFCollider(self.field), mass_properties=props, position=(0, 0, .36))


def project_balls(graph, fluid, state, boundary, mass, dt):
    """Resolve spheres in model order, sharing each impulse across simultaneous hits."""
    # A single workgroup can reduce all impacts on a ball without leaving
    # the shader. The next ball sees the corrected positions and velocities.
    shader = direct.Shader.compile("""#version 450
layout(local_size_x=128) in;
layout(push_constant) uniform Step {
    uint ball, count;
    float dt, reach, massRatio, forceScale;
};
layout(std430,binding=0) readonly buffer State { float state[]; };
layout(std430,binding=1) buffer Positions { float x[]; };
layout(std430,binding=2) buffer Velocities { float v[]; };
layout(std430,binding=3) buffer Loads { float load[]; };
shared vec4 impacts[gl_WorkGroupSize.x];

// A centred sphere has no normal reaction torque. Spin contributes
// only to tangential drag, already included in the boundary loads.
bool contact(uint i, vec3 center, vec3 speed, out vec3 normal, out float approach) {
    vec3 d = vec3(x[i],x[i+1],x[i+2]) - center;
    float r2 = dot(d,d);
    if (r2 > reach*reach) return false;
    normal = r2 > 1e-16 ? d*inversesqrt(r2) : vec3(0,0,1);
    approach = max(0, dot(speed - vec3(v[i],v[i+1],v[i+2]), normal));
    return true;
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint s = 13*ball;
    vec3 speed = vec3(state[s+7],state[s+8],state[s+9]);
    vec3 center = vec3(state[s],state[s+1],state[s+2]) + dt*speed;
    vec3 n;
    float approach;
    vec4 total = vec4(0);
    for (uint i = 3*lane; i < 3*count; i += 3*gl_WorkGroupSize.x) {
        if (contact(i,center,speed,n,approach) && approach > 0)
            total += vec4(approach*n,1);
    }
    impacts[lane] = total;
    barrier();
    for (uint stride = gl_WorkGroupSize.x/2; stride > 0; stride >>= 1) {
        if (lane < stride) impacts[lane] += impacts[lane + stride];
        barrier();
    }
    float scale = 1/(1 + massRatio*impacts[0].w);
    if (lane < 3) load[6*ball+lane] -= forceScale*scale*impacts[0][lane];
    // Each lane owns the same particles on both passes. Recheck the
    // distance to avoid storing an impulse for every particle-ball pair.
    for (uint i = 3*lane; i < 3*count; i += 3*gl_WorkGroupSize.x) {
        if (!contact(i,center,speed,n,approach)) continue;
        vec3 dv = scale*approach*n;
        vec3 p = center + reach*n;
        for (uint j = 0; j < 3; ++j) {
            x[i+j] = p[j];
            v[i+j] += dv[j];
        }
    }
}
""", direct.ShaderType.COMPUTE)
    push = struct.Struct("=2I4f")
    pipeline = graph.device.add_compute_pipeline(shader, binding_count=4, push_constant_bytes=push.size)
    access = direct.ComputeAccess
    bindings = [direct.ComputeBinding(state.view.buffer, access.READ)]
    bindings.extend(direct.ComputeBinding(t.view.buffer, access.READ_WRITE)
                    for t in (fluid.positions, fluid.velocities, boundary))
    sequence = tensor.Sequence()
    for i in range(state.view.shape[0]):
        data = push.pack(i, fluid.count, dt, BALL_RADIUS+fluid.radius, fluid.mass/mass, fluid.mass/dt)
        sequence.append_dispatch(pipeline, bindings, (1, 1, 1), data)
    return sequence


class Pool:
    def __init__(self, device, *, duck=False, balls=0, density=1.):
        water = self.water = Water(density)
        self.fluid = physics.Particles(device, water.positions(), mass=water.mass, radius=.5*water.spacing,
                                       host_visible=device.window() is None)
        fluid = self.fluid
        self.count = fluid.count
        self.density = tensor.Tensor(device, (self.count,))
        self.density.view.buffer.set_data(0, array("f", [1]) * self.count)

        graph = tensor.StreamGraph(device)
        neighbours = fluid.index(water.h, query_radius=1.15*water.h, cache_capacity=72).query(graph)
        # The index excludes self. Add W(0) explicitly and compensate at the glass.
        weights = neighbours.sum(water.poly6)
        rho = 315*water.mass/(64*math.pi*water.h**3) * (1 + graph.input(weights))
        model = physics.Model()
        # The renderer reads the toy poses from the start of the buffer.
        self.duck = Duck(model) if duck else None
        self.glass = glass_field()
        glass = physics.SDFCollider(self.glass, sample_spacing=BASE_SPACING)
        self.balls = balls
        if balls:
            # Keep the enclosing glass dense. Its bounds include every particle.
            enclosure, toys = physics.Model(), physics.Model()
            enclosure.add_static(glass)
            mass = .36 * (4/3)*math.pi*BALL_RADIUS**3
            for i in range(balls):
                angle = i*math.pi*(3-math.sqrt(5))
                r = .76*math.sqrt((i+.5)/balls)
                center = (r*math.cos(angle), r*math.sin(angle), .35)
                for group in (model, toys):
                    group.add_rigid(physics.Sphere(BALL_RADIUS), mass=mass, position=center)
        # AVBD assigns each body its pairs with later bodies. Putting the
        # glass last spreads the expensive bowl tests across the ball lanes.
        model.add_static(glass)
        solver = physics.AVBD(continuous=True, warm_start=True)
        self.system = physics.ParticleCoupling(fluid, model, solver=solver)
        if balls:
            contact = enclosure.particle_contacts(enclosure.initial_state(), graph.input(fluid.positions),
                                                  water.h - fluid.radius, radius=fluid.radius)
            rows = tensor.Tensor(device, (balls,), dtype=uint32)
            rows.view.buffer.set_data(0, array("I", range(balls)))
            state = physics.RigidState(*(field[graph.input(rows)] for field in self.system.state(graph)))
            # Size the sparse rows by the number of particles within kernel reach.
            capacity = math.ceil(192*((BALL_RADIUS/water.spacing + 2)/(BALL_RADIUS/BASE_SPACING + 2))**3)
            self.query = physics.ParticleRigidQuery(graph, fluid, toys, state, water.h - fluid.radius,
                                                   capacity=capacity, dt=water.dt)
            rho = rho + self.query.sum(lambda hit: water.wall_density(hit.distance))
        else:
            contact = self.system.contacts(graph, water.h - fluid.radius)
        rho = rho + tensor.sum(contact.active * water.wall_density(contact.distance), axis=0)
        graph.output(rho, self.density)
        forces = neighbours.sum(water.interaction, self.density, fluid.velocities)
        gravity = tensor.stack([tensor.Expr(0.), tensor.Expr(0.), tensor.Expr(-9.81)])
        force = graph.input(forces) + water.mass * gravity
        loads = contact.couple(water.boundary_force(contact, graph.input(self.density), graph.input(fluid.velocities)))
        if balls:
            extra = self.query.couple(water.boundary_force, self.density, fluid.velocities)
            # The static glass needs no reaction. Keep its last load row zero.
            wrench = tensor.concat([extra.forces, extra.torques], axis=2)
            packed = tensor.concat([wrench, tensor.full((1, 1, 6), 0.)], axis=0).transpose(0, 1)
            boundary = tensor.Tensor(device, packed.shape)
            graph.output(packed, boundary)
            total = force + (loads.particles + extra.particles)
            v = graph.snapshot(graph.input(fluid.velocities) + (water.dt/water.mass)*total)
            x = graph.input(fluid.positions) + water.dt*v
            glass_hit = enclosure.resolve_particles(enclosure.initial_state(), x, v, water.dt,
                                                     mass=water.mass, radius=fluid.radius)
            corrected = graph.snapshot(tensor.stack([glass_hit.positions, glass_hit.velocities]))
            graph.output(corrected[:, :, 0], fluid.positions)
            graph.output(corrected[:, :, 1], fluid.velocities)
            sequence = project_balls(graph, fluid, self.query.state, boundary, mass, water.dt)
            self.system.world.append_step(sequence, water.dt, loads=boundary.view)
            graph.stage(sequence)
        else:
            self.system.step(graph, force, water.dt, loads=loads)
        self.step = graph.compile()

    def reset(self):
        self.system.reset()
        self.density.view.buffer.set_data(0, array("f", [1]) * self.count)


# Grid storage is z, y, x with the channels of each sample adjacent.
SCALE = 65536.
OUTER = 1.048
RIM = .27
GLASS = 1.51
SURFACE = .48
EPS = .0002
MAP_WIDTH = 3.6
CAMERA = struct.Struct("=5f")


class DuckRays:
    """Build the Blender hierarchy once in the rigid body's local frame."""

    def __init__(self, device, pool):
        from hotfish import linalg, pyscene

        self.pose = pool.system.world.pose_tensor
        self.water = pool.water
        duck = pool.duck
        field = duck.field
        self.distance = tensor.Tensor(device, tuple(reversed(field.size)))
        self.distance.view.buffer.set_data(0, memoryview(field).cast("B"))
        self.bounds = field.origin, tuple(a + field.voxel_size*(n-1) for a, n in zip(field.origin, field.size))
        self.scene = device.ray_scene()
        palette, corners = {}, []

        def visit(node, transform, material=None):
            if isinstance(node, pyscene.Apply):
                for item in node.state:
                    if isinstance(item, pyscene.Transform):
                        transform = transform * linalg.Mat4f(*(linalg.Vec4f(*c) for c in item.matrix))
                    elif isinstance(item, pyscene.Material):
                        material = item
                for action in node.actions:
                    visit(action, transform, material)
            elif isinstance(node, pyscene.Parallel):
                for child in node.children:
                    visit(child, transform, material)
            elif isinstance(node, pyscene.Mesh):
                surface = (*material.param("baseColor"), material.param("roughness"))
                index = palette.setdefault(surface, len(palette))
                mesh = node.geometry().to_triangle_mesh()
                self.scene.add_instance(device.ray_geometry(mesh), transform, material=index)
                for v in product(*zip(mesh.bounds.min, mesh.bounds.max)):
                    corners.append(transform * linalg.Vec4f(*v, 1))

        scale = linalg.Mat4f.identity()
        scale[0].x = scale[1].y = scale[2].z = DUCK_SCALE
        visit(duck.root, scale)
        self.scene.build()
        axes = list(zip(*corners))[:3]
        self.center = tuple(.5*(min(a) + max(a)) for a in axes)
        self.radius = .5*math.hypot(*(max(a) - min(a) for a in axes))
        self.materials = tensor.Tensor(device, (len(palette), 4))
        self.materials.view.buffer.set_data(0, array("f", (v for surface in palette for v in surface)))


class DuckSurface:
    """Transform the rays using the same GPU pose as the water boundary."""

    def __init__(self, g, duck):
        self.g, self.scene = g, duck.scene
        pose = g.storage(duck.pose)
        self.origin = g.vec3(pose[0], pose[1], pose[2])
        self.axis, self.real = g.vec3(pose[3], pose[4], pose[5]), pose[6]
        self.center = self.origin + self.rotate(g.constant(duck.center))
        self.materials = duck.materials

    def rotate(self, v, inverse=False):
        t = 2 * self.g.cross(self.axis, v)
        return v + (-self.real if inverse else self.real)*t + self.g.cross(self.axis, t)

    def trace(self, p, d, limit):
        ray = self.g.ray(self.rotate(p - self.origin, True), self.rotate(d, True))
        return self.g.trace(self.scene, ray, t_min=0., t_max=limit)

    def shade(self, hit, d):
        g = self.g
        palette = g.storage(self.materials)
        i = 4*g.int(hit.material)
        base = g.vec3(palette[i], palette[i+1], palette[i+2])
        rough = palette[i+3]
        n = self.rotate(hit.shading_normal)
        n = g.select(g.dot(n, d) > 0, -n, n)
        light = g.normalize((-.44, .18, 1.))
        start = hit.position + EPS*hit.normal
        visible = g.visible(self.scene, start, start + self.rotate(light, True))
        sky = .5 + .5*n.z
        key = visible * g.max(0, g.dot(n, light))
        fill = g.max(0, g.dot(n, g.normalize((.4, -1., .5))))
        diffuse = base * (.085 + .32*sky + .60*key + .42*fill)
        # A broad white softbox and a narrower edge light reflected in the vinyl.
        r = g.reflect(d, n)
        gloss = 2 / (rough*rough + .012)
        softbox = g.pow(g.max(0, g.dot(r, g.normalize((.35, -.8, .75)))), gloss)
        edge = g.pow(g.max(0, g.dot(r, light)), gloss*2)
        fresnel = g.fresnel(g.clamp(-g.dot(n, d), 0., 1.), 1., 1.46)
        return diffuse + fresnel * (.06 + .38*sky + 9*softbox + 13*visible*edge)


def clear(target):
    g = ShaderGraph.compute(math.prod(target.view.shape))
    g.storage(target, "write")[g.x] = 0
    return g


def splat(pool, total):
    """Deposit particle mass using fixed point additions, including isolated drops."""
    water = pool.water
    grid = total.view.shape[0]
    voxel = 2 / (grid-1)
    g = ShaderGraph.compute(pool.count)
    x = g.storage(pool.fluid.positions)
    rho = g.storage(pool.density)
    volume = g.storage(total, "update")
    i = 3*g.x
    p = (g.vec3(x[i], x[i+1], x[i+2]) + 1) / voxel
    r = g.mix(water.spacing, water.splat_radius, g.smoothstep(.35, .6, rho[g.x]))
    lo = g.max(g.ceil(p - r/voxel), 0)
    hi = g.min(p + r/voxel, grid-1)
    coeff = SCALE*water.mass*315 / (64*math.pi*r*r*r)

    def deposit(x, y, z):
        d = (g.vec3(g.float(x), g.float(y), g.float(z)) - p) * (voxel/r)
        w = 1 - g.dot(d, d)
        with g.when(w > 0):
            volume.atomic_add(x + grid*(y + grid*z), g.int(g.round(coeff*w*w*w)))

    def row(y, z):
        g.for_range(g.int(lo.x), g.int(hi.x)+1, lambda x: deposit(x, y, z))

    def plane(z):
        g.for_range(g.int(lo.y), g.int(hi.y)+1, lambda y: row(y, z))

    g.for_range(g.int(lo.z), g.int(hi.z)+1, plane)
    return g


def extend_to_duck(total, duck):
    """Correct the missing kernel support so the waterline reaches the hull."""
    grid = total.view.shape[0]
    voxel = 2 / (grid-1)
    g = ShaderGraph.compute((grid, grid, grid), (4, 4, 4))
    volume = g.storage(total, "update")
    toy = DuckSurface(g, duck)
    field = g.field(duck.distance, duck.bounds)
    p = voxel*g.vec3(g.float(g.x), g.float(g.y), g.float(g.z)) - 1
    i = g.x + grid*(g.y + grid*g.z)
    with g.when(volume[i] > 0):
        distance = field.sample(toy.rotate(p - toy.origin, True))
        # Limit the extrapolation inside the solid, where support tends to zero.
        support = 1 - half_space(g.clamp(distance/duck.water.splat_radius, -.4, 1.))
        volume[i] = g.int(g.round(g.float(volume[i])/support))
    return g


def gradient(total, field):
    grid = total.view.shape[0]
    voxel = 2 / (grid-1)
    g = ShaderGraph.compute((grid, grid, grid), (4, 4, 4))
    volume, output = g.storage(total), g.storage(field, "write")
    i = g.x + grid*(g.y + grid*g.z)

    def density(j):
        return g.float(volume[j]) / SCALE

    for axis, coord in enumerate((g.x, g.y, g.z)):
        stride = grid**axis
        lo = g.select(coord > 0, i-stride, i)
        hi = g.select(coord < grid-1, i+stride, i)
        output[4*i+axis] = (density(hi) - density(lo)) / (2*voxel)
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


def transport(g, field, p, d, right, flux=None, diffraction=None, duck=None, balls=None):
    """Follow the same glass, air and graded water interfaces for both passes."""
    intervals = field.view.shape[0]-1
    voxel = 2 / intervals
    volume = g.field(field, bounds=((-1, -1, -1), (1, 1, 1)))

    toy = DuckSurface(g, duck) if duck else None
    black = g.constant((0., 0., 0.))
    if balls:
        poses, count = balls
        centers = g.storage(poses)

    def lookup(point):
        # Continue the fluid across the last two voxels near the glass.
        limit = 1 - .06*64/intervals
        return volume.sample(point * g.min(1, limit/g.max(.001, g.length(point))))

    def interface(p, d, n, before, after, color, weight, reflect_toy=False):
        n = g.select(g.dot(n, d) > 0, -n, n)
        t = g.refract(d, n, before/after)
        r = g.reflect(d, n)

        def transmit():
            f = g.fresnel(-g.dot(n, d), before, after)
            reflected = color
            if flux is not None:
                light = studio(g, flux, p, r)
                if toy and reflect_toy:
                    hit = toy.trace(p, r, 2.)
                    light = g.branch(hit.hit, lambda: toy.shade(hit, r), lambda: light)
                reflected += weight*f*light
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
            step = g.min(voxel, wall)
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
            if toy:
                # Test only the segment up to the next refractive interface.
                # The bounding sphere rejects distant steps before BVH traversal.
                def probe():
                    hit = toy.trace(p, d, ds)

                    def shade():
                        # Sample just off the vinyl to account for the missing
                        # particle support at the boundary. Water screens the fill light.
                        outside = p + hit.distance*d + duck.water.spacing*toy.rotate(hit.normal)
                        cover = g.smoothstep(.2, .8, lookup(outside).w)
                        light = g.mix((1., 1., 1.), (.32, .58, .74), cover)
                        return light*toy.shade(hit, d) + cover*(.007, .032, .044)

                    rgb = g.branch(hit.hit, shade, lambda: black) if flux is not None else black
                    return g.select(hit.hit, hit.distance, -1.), rgb

                offset = p - toy.center
                distance, radiance = g.branch(g.dot(offset, offset) < (duck.radius + voxel)**2,
                                              probe, lambda: (-1., black))
                ds = g.select(distance >= 0, distance, ds)
            if balls:
                # Shade only the nearest hit on this segment.
                def offset(i):
                    j = 7*i
                    return p - g.vec3(centers[j], centers[j+1], centers[j+2])

                def probe_ball(state):
                    i, nearest, hit = state
                    delta = offset(i)
                    along = g.dot(delta, d)
                    disc = along*along + BALL_RADIUS**2 - g.dot(delta, delta)
                    t = -along - g.sqrt(g.max(0., disc))
                    take = (disc > 0) & (t > 0) & (t < nearest)
                    return i+1, g.select(take, t, nearest), g.select(take, i, hit)

                _, nearest, hit = g.iterate((g.int(0), ds, g.int(-1)), probe_ball, max_iterations=count)
                radiance = black
                if flux is not None:
                    def shade_ball():
                        n = (offset(hit) + nearest*d)/BALL_RADIUS
                        base = .5 + .46*g.cos(g.vec3(0., 2.1, 4.2) + 2.4*g.float(hit+1))
                        shade = .24 + .72*g.max(0., g.dot(n, g.normalize((-.44, .18, 1.))))
                        shine = g.pow(g.max(0., g.reflect(d, n).z), 24.)
                        return base*shade + .7*shine

                    radiance = g.branch(hit >= 0, shade_ball, lambda: black)
                distance = g.select(hit >= 0, nearest, -1.)
                ds = nearest
            mass = column + g.select(wet, ds*.5*(a.w + g.select(crossing, SURFACE, end.w)), 0.)
            phase = curvature
            if diffraction is not None:
                def bend():
                    offset = voxel*right
                    return curvature + ds*(.5*(lookup(p+offset).w + lookup(p-offset).w) - a.w)
                phase = g.branch(wet & (diffraction > 0), bend, lambda: curvature)
            q = p + ds*d

            def surface():
                n = g.normalize(lookup(q).xyz)
                before = g.select(wet, water(SURFACE), 1.)
                after = g.select(wet, 1., water(SURFACE))
                ray, rgb, energy = interface(q, d, n, before, after, color, weight, reflect_toy=True)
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

            def propagate():
                return g.branch(crossing, surface, lambda: g.branch(ds == wall, boundary, graded))

            if toy or balls:
                def opaque():
                    rgb = color + weight * through_water(g, radiance, mass)
                    return q, d, rgb, 0.

                result = g.branch(distance >= 0, opaque, propagate)
            else:
                result = propagate()
            return (*result, mass, phase)

        return g.branch(radius2 >= 1, shell, interior)

    b = g.dot(p, d)
    disc = b*b - g.dot(p, p) + OUTER**2

    def enter():
        q = p + (-b - g.sqrt(disc))*d
        ray, color, weight = g.branch(q.z < RIM,
            lambda: interface(q, d, g.normalize(q), 1., GLASS, black, 1.),
            lambda: (d, black, 1.))
        return g.iterate((q + EPS*ray, ray, color, weight, 0., 0.), advance,
                         lambda state: (state[3] > 0) & (g.dot(state[0], state[0]) < OUTER**2),
                         max_iterations=math.ceil(180*intervals/64))

    return g.branch(disc > 0, enter, lambda: (p, d, black, 1., 0., 0.))


def through_water(g, light, column):
    return light*g.exp(-column*(.23, .055, .035)) + column*(.001, .04, .06)


def caustics(field, flux, duck=None, balls=None):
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
        p, d, _, energy, column, _ = transport(g, field, p, d, u, duck=duck, balls=balls)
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


def camera_shader(field, flux, pixels=None, duck=None, balls=None):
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
    p = (0, 0, -.18 if duck else -.32) - 4.2*view
    uv = (pixel - .5*size) / g.min(size.y, size.x*.74)
    d = g.normalize(view + .53*(uv.x*right - uv.y*g.cross(right, view)))
    light = g.storage(flux)
    p, d, color, weight, column, curvature = transport(g, field, p, d, right, light, diffraction, duck, balls)
    background = studio(g, light, p, d)

    def diffract():
        voxel = 2 / (field.view.shape[0]-1)
        # Thin phase screen with equal power sent to orders +1 and -1.
        wavelengths = (.00065, .00055, .00045)
        power = (2/9)*(1-g.cos(2*math.pi*.04*curvature/wavelengths))
        channels = []
        for i, wavelength in enumerate(wavelengths):
            delta = right * wavelength/(3*voxel)
            sides = studio(g, light, p, g.normalize(d+delta))[i] + studio(g, light, p, g.normalize(d-delta))[i]
            channels.append(background[i] + power[i]*(sides-2*background[i]))
        return g.vec3(*channels)

    background = g.branch((diffraction > 0) & (column > 0), diffract, lambda: background)
    rgb = color + weight*through_water(g, background, column)
    if pixels is None:
        g.fragment(g.vec4(rgb, 1))
    else:
        output = g.storage(pixels, "write")
        output[g.x + g.y*width] = g.pack_unorm4x8(g.vec4(g.pow(rgb, 1/2.2), 1))
    return g


class Bowl:
    def __init__(self, device, pool):
        self.duck = DuckRays(device, pool) if pool.duck else None
        self.balls = (pool.system.world.pose_tensor, pool.balls) if pool.balls else None
        self.yaw, self.pitch = (.96, .63) if self.duck or self.balls else (.21, .465)
        self.diffraction = True
        shape = (pool.water.grid,)*3
        total = tensor.Tensor(device, shape, dtype=int32)
        self.field = tensor.Tensor(device, (*shape, 4))
        self.flux = tensor.Tensor(device, (LIGHT_MAP, LIGHT_MAP), dtype=uint32)
        self.volume = tensor.Sequence()
        passes = [clear(total), splat(pool, total)]
        if self.duck:
            passes.append(extend_to_duck(total, self.duck))
        passes.extend([gradient(total, self.field), clear(self.flux), caustics(self.field, self.flux, self.duck, self.balls)])
        for graph in passes:
            graph.compile(device).append(self.volume)

    def camera(self, width, height):
        return CAMERA.pack(width, height, self.yaw, self.pitch, self.diffraction)

    def capture(self, device, path):
        width, height = 800, 540
        pixels = tensor.Tensor(device, (height, width), host_visible=True, dtype=uint32)
        trace = camera_shader(self.field, self.flux, pixels, self.duck, self.balls).compile(device)
        self.volume.run(device)
        trace.run(device, self.camera(width, height))
        rgba = pixels.view.buffer.get_data()
        rgb = bytearray(width*height*3)
        for i in range(3):
            rgb[i::3] = rgba[i::4]
        path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)

    def attach(self, window):
        self.pipeline = camera_shader(self.field, self.flux, duck=self.duck, balls=self.balls).compile(window)

    def draw(self, frame):
        size = frame.framebuffer_size()
        self.pipeline.draw(frame, self.camera(size.width, size.height))


def headless(args):
    device = direct.Device(validation=args.validation)
    pool = Pool(device, duck=args.duck, balls=args.balls, density=args.density)
    frames = args.frames or 60
    start = perf_counter()
    for _ in range(frames):
        pool.step.run(device, pool.water.substeps)
    elapsed = perf_counter() - start
    positions, velocities = (list(struct.iter_unpack("=3f", t.view.buffer.get_data()))
                             for t in (pool.fluid.positions, pool.fluid.velocities))
    if not all(all(map(math.isfinite, (*x, *v))) for x, v in zip(positions, velocities)):
        raise RuntimeError("non-finite particle state")
    # Test against the actual glass so splashes can pass over the open rim.
    if any(pool.glass.sample(x)[0] < pool.fluid.radius - .001 for x in positions):
        raise RuntimeError("particle intersects the glass")
    center = tuple(sum(row[i] for row in positions) / pool.count for i in range(3))
    speed = max(math.hypot(*v) for v in velocities)
    print(f"{pool.count} particles, {frames * pool.water.substeps} steps, {1000*elapsed/frames:.2f} ms/frame")
    print(f"Centre of mass {center[0]:+.4f} {center[1]:+.4f} {center[2]:+.4f}, peak speed {speed:.4f}")
    if pool.balls:
        poses = list(struct.iter_unpack("=7f", pool.system.world.pose_tensor.view.buffer.get_data()))[:pool.balls]
        if len(poses) != pool.balls or not all(map(math.isfinite, (v for pose in poses for v in pose))):
            raise RuntimeError("invalid ball state")
        print(f"{pool.balls} balls, lowest centre {min(p[2] for p in poses):+.4f}")
    if pool.duck:
        world = pool.system.world
        velocity = world.rigid_velocity(pool.duck.body)
        state = (struct.unpack_from("=7f", world.pose_tensor.view.buffer.get_data()) +
                 struct.unpack("=3f4x3f", velocity.buffer.get_data(velocity.offset, 28)))
        if not all(map(math.isfinite, state)):
            raise RuntimeError("non-finite duck state")
        print(f"Duck origin {state[0]:+.4f} {state[1]:+.4f} {state[2]:+.4f}, vertical speed {state[9]:+.4f}")
    if args.output:
        Bowl(device, pool).capture(device, args.output)


def interactive(args):
    flags = direct.WindowCreateFlags
    window = direct.Window(title="Hotfish | Smoothed Particle Hydrodynamics", width=1080, height=720,
                           flags=flags.ENABLE_VALIDATION if args.validation else flags.DEFAULT)
    pool = Pool(window, duck=args.duck, balls=args.balls, density=args.density)
    bowl = Bowl(window, pool)
    bowl.attach(window)
    paused, drag = False, None
    shown, remainder = 0, 0.
    substeps = pool.water.substeps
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
            remainder = min(2*substeps, remainder + elapsed * 60 * substeps)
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
    toys = parser.add_mutually_exclusive_group()
    toys.add_argument("--balls", type=int, default=0, help="Drop 1 to 32 floating balls into the bowl")
    toys.add_argument("--duck", action="store_true", help="Drop the duck into the water")
    parser.add_argument("--density", "--particle-density", type=float, default=1., metavar="FACTOR",
                        help="Multiply water particles per unit volume by 1 to 8 (default 1)")
    parser.add_argument("--headless", action="store_true", help="Check the solver without a window")
    parser.add_argument("--frames", type=int, help="Run a fixed number of frames at 60 Hz (headless default 60)")
    parser.add_argument("--output", type=Path, help="Save the last headless frame as a binary PPM")
    parser.add_argument("--validation", action="store_true", help="Enable Vulkan validation")
    args = parser.parse_args()
    if not 1 <= args.density <= 8:
        parser.error("expected a particle density multiplier from 1 to 8")
    if not 0 <= args.balls <= 32:
        parser.error("expected 0 to 32 balls")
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
