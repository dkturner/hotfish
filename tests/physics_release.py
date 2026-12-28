# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless articulated physics cases run by release_checks.py physics."""

import argparse
from contextlib import nullcontext
from math import hypot, isclose, isfinite
from pathlib import Path
from struct import iter_unpack, pack, unpack
import sys

from hotfish import direct, geom, physics, tensor


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(view):
    data = view.buffer.get_data(view.offset, view.byte_size)
    return unpack(f"={len(data) // 4}f", data)


def collision_rows(world):
    view = world.collision_stats_tensor.view
    data = view.buffer.get_data(view.offset, view.byte_size)
    values = unpack(f"={len(data) // 4}I", data)
    return list(zip(values[::4], values[1::4], values[2::4], values[3::4]))


def solver_rows(world):
    view = world.solver_stats_tensor.view
    return list(iter_unpack("=2I", view.buffer.get_data(view.offset, view.byte_size)))


def world_snapshot(world):
    return tuple(read(storage.view) for storage in (world.pose_tensor, world.position_tensor,
                                                    world.joint_tensor, world.contact_force_tensor))


def check_collision_search(device):
    model = physics.Model(gravity=(0, 0, -3))
    start = [(-2., 0., -.19)] + [(4. + i * .7, 0., .2) for i in range(23)]
    for position in start[:8]:
        model.add_rigid(physics.Sphere(.12), mass=.4, position=position)
    model.add_static(physics.Plane(), position=(0, 0, -.3))
    for position in start[8:]:
        model.add_rigid(physics.Sphere(.12), mass=.4, position=position)
    moving = model.add_rigid(physics.Sphere(.14), mass=.35, position=(-4, 0, 1))
    proxy = geom.PolygonMesh.cuboid(.28, .24, .12).edit().translate((.03, -.02, 0)).finish()
    sdf = geom.SignedDistanceField.from_mesh(proxy, voxel_size=.025, padding=.08)
    platform = model.add_kinematic(physics.SDFCollider(sdf, margin=.006), position=(5, 0, 1))
    cells, side = 8, 9
    vertices = [(x / cells - .5, y / cells - .5, 0) for y in range(side) for x in range(side)]
    faces = []
    for y in range(cells):
        for x in range(cells):
            i = y * side + x
            faces.extend(((i, i + 1, i + side + 1), (i, i + side + 1, i + side)))
    shell = model.add_shell(geom.TriangleMesh(vertices, faces), thickness=.006)
    model.pin_vertices(shell, [0, side - 1, side * (side - 1), side * side - 1])

    def drive(world):
        world.set_rigid_state(moving, physics.Pose((.24, .18, .11)), linear_velocity=(0, 0, -.15))
        world.set_kinematic_pose(platform, physics.Pose((-.26, -.01, -.04), (.12, 0, 0, .992774)),
                                 linear_velocity=(0, 0, .1))
        trace = []
        for _ in range(12):
            world.step(1 / 240, substeps=2)
            trace.append((collision_rows(world), read(world.contact_force_tensor.view)))
        return world_snapshot(world), trace

    accelerated = model.compile(device, batch_size=2)
    direct_scan = model.compile(device, solver=physics.AVBD(broad_phase=False), batch_size=2)
    actual, trace = drive(accelerated)
    expected, baseline = drive(direct_scan)
    for group_a, group_b in zip(actual, expected):
        require(all(isfinite(a) and isclose(a, b, rel_tol=.003, abs_tol=.001) for a, b in zip(group_a, group_b)),
                f"broad phase changed the brute-force result by {max(abs(a-b) for a, b in zip(group_a, group_b)):.6g}")
    peaks = [max(stats[env][1] for stats, _ in trace) for env in range(2)]
    require(peaks[0] > peaks[1] > 0,
            f"expected both environments to contact their floor and only one to hit the patch: {peaks}")
    for (fast, forces), (slow, reference) in zip(trace, baseline):
        for a, b in zip(fast, slow):
            require(a[1:] == b[1:] and a[0] * 2 < b[0],
                    f"expected fewer candidate tests and the same contacts: {a} versus {b}")
        require(all(isclose(a, b, rel_tol=.003, abs_tol=.002) for a, b in zip(forces, reference)),
                "broad phase changed the brute-force contact forces")
    accelerated.reset()
    require(drive(accelerated) == (actual, trace), "hierarchy traversal and contact lists changed replay")
    initial_capacity = accelerated.contact_capacity
    accelerated.reserve_max_contacts()
    direct_scan.reserve_contacts(2**32 - 1)
    require(accelerated.contact_capacity == direct_scan.contact_capacity > initial_capacity,
            "maximum reservation failed to grow past the initial contact estimate")
    print(f"Collision search passed: {trace[0][0][0][0]} candidates versus {baseline[0][0][0][0]}, {peaks[0]} peak contacts")


def check_collision_overflow(device):
    model = physics.Model()
    model.add_static(physics.Plane())
    settled = model.add_rigid(physics.Sphere(.12), mass=.4, position=(.55, 0, .12))
    falling = model.add_rigid(physics.Sphere(.12), mass=.4, position=(0, 0, .5))
    model.add_joint(physics.JointType.SLIDER, None, settled, anchor=(.55, 0, .12), axis=(1, 0, 0),
                    settings=physics.JointSettings(stiffness=0, damping=0, angular_stiffness=0, angular_damping=0))
    patch = geom.TriangleMesh([(3, 0, .3), (3.2, 0, .3), (3, .2, .3)], [(0, 1, 2)])
    model.add_shell(patch, thickness=.008)
    batch = 33
    compact = model.compile(device, solver=physics.AVBD(contact_capacity=1), batch_size=batch, contact_report=True)
    reference = model.compile(device, batch_size=batch)

    def initialize(world):
        world.set_rigid_state(settled, physics.Pose((.55, 0, .12)), linear_velocity=(.4, 0, 0))
        world.set_rigid_state(falling, physics.Pose((0, 0, .129)), linear_velocity=(0, 0, -.175), instance=batch - 1)
        # The first substep has one contact. A second contact appears on a later substep in environment 32.

    def complete_snapshot(world):
        return world_snapshot(world), read(world.rigid_velocity(settled)), read(world.rigid_velocity(falling, batch - 1))

    initialize(compact)
    initialize(reference)
    before = complete_snapshot(compact)
    compact.submit(.06, substeps=3).wait()
    stats = collision_rows(compact)
    status = compact.collision_status()
    require(status.rolled_back and status.overflowing_instances == [batch - 1],
            "overflow status should distinguish the failed environment from the batch rollback")
    require(all(row[2:] == (0, 1) for row in stats[:-1]) and stats[-1][2:] == (1, 1),
            f"overflow in one workgroup did not roll back the full batch: {stats}")
    require(solver_rows(compact) == [(0, 0)] * batch, "rolled-back substeps were counted as completed")
    require(all(compact.contact_report(i) == [] for i in range(batch)), "rolled-back contacts were published")
    require(complete_snapshot(compact) == before, "failed step changed pose, velocity or force observations")
    compact.submit(.02).wait()
    require(complete_snapshot(compact) == before and collision_rows(compact) == stats,
            "a queued step advanced or hid the failed batch before the storage was grown")
    require(compact.retry_overflow(.06, substeps=3), "submitted overflow did not retry")
    require(not compact.retry_overflow(.06, substeps=3), "successful retry advanced twice")
    status = compact.collision_status()
    require(not status.rolled_back and not status.overflowing_instances, "retry left stale overflow flags")
    reference.step(.06, substeps=3)
    expected = complete_snapshot(reference)
    require(len(compact.contact_report(batch - 1)) == 2, "retry failed to publish the two floor contacts")
    require(complete_snapshot(compact) == expected and collision_rows(compact) == collision_rows(reference),
            "explicit retry after growing the buffer disagrees with the reference step")

    guaranteed = model.compile(device, solver=physics.AVBD(contact_capacity=1), batch_size=batch)
    initialize(guaranteed)
    guaranteed.reserve_max_contacts()
    capacity = guaranteed.contact_capacity
    # The default allocation covers the full bound for this small model.
    require(capacity == reference.contact_capacity and capacity > 1, "maximum contact reservation was too small")
    guaranteed.reserve_max_contacts()
    require(guaranteed.contact_capacity == capacity and complete_snapshot(guaranteed) == before,
            "reserving maximum contact storage twice changed the capacity or simulation state")
    guaranteed.submit(.06, substeps=3).wait()
    require(complete_snapshot(guaranteed) == expected and collision_rows(guaranteed) == collision_rows(reference),
            "one asynchronous step with maximum contact storage disagrees with the reference")

    # Repeat through the blocking API, which retries internally. Exercise the recorded API before that retry.
    automatic = model.compile(device, solver=physics.AVBD(contact_capacity=1), batch_size=batch)
    initialize(automatic)
    before_recording = complete_snapshot(automatic)
    with direct.DrawScope(device) as frame:
        automatic.record(frame, .06, substeps=3)
        frame.submit().wait()
    require(complete_snapshot(automatic) == before_recording and collision_rows(automatic)[0][3] == 1,
            "recorded solve exposed a partially advanced world after overflow")
    require(automatic.collision_status().overflowing_instances == [batch - 1],
            "recorded overflow lost the failing environment")
    require(automatic.retry_overflow(.06, substeps=3), "recorded overflow did not retry")
    require(automatic.contact_capacity >= 2 and complete_snapshot(automatic) == expected,
            "blocking solve failed to grow contact storage and replay the step")
    print("Collision overflow passed: full batched rollback, recorded rollback and synchronous retry")


def check_single_rigid_world(device):
    model = physics.Model()
    model.add_static(physics.Plane())
    bodies = [model.add_rigid(physics.Sphere(.1), mass=.5, position=(0, 0, z))
              for z in (.095, .28, .465)]
    hinge = model.add_joint(physics.JointType.HINGE, None, bodies[-1], anchor=(0, 0, .465),
                            axis=(0, 1, 0))
    model.add_motor(hinge, max_effort=.3)
    single = model.compile(device, solver=physics.AVBD(contact_capacity=1))
    batch = model.compile(device, batch_size=2)
    single.set_motor_commands([.2])
    batch.set_motor_commands([.2])
    initial = world_snapshot(single)
    single.submit(1 / 240, substeps=2).wait()
    require(collision_rows(single)[0][3] == 1 and world_snapshot(single) == initial,
            "single-world contact overflow failed to restore the initial state")
    for _ in range(12):
        single.step(1 / 240, substeps=2)
        batch.step(1 / 240, substeps=2)
        require(collision_rows(single)[0] == collision_rows(batch)[0], "contact counts differ")
        for a, b in zip(world_snapshot(single), world_snapshot(batch)):
            require(all(isclose(x, y, rel_tol=.001, abs_tol=.0002) for x, y in zip(a, b)),
                    "single rigid world disagrees with batched solve")
        for body in bodies:
            require(all(isclose(x, y, rel_tol=.001, abs_tol=.0002) for x, y in
                        zip(read(single.rigid_velocity(body)), read(batch.rigid_velocity(body)))),
                    "single rigid body velocity disagrees with batched solve")
    print("Single rigid world passed: ordered stack contacts, motor, forces and overflow retry")


def check_contact_report(device):
    model = physics.Model(gravity=(0, 0, 0))
    floor = model.add_kinematic(physics.Plane())
    box = model.add_rigid(physics.Box((1, .5, .25)), mass=1, position=(2, 3, .125))
    model.add_rigid(physics.Sphere(.125), mass=1, position=(0, 0, 10))
    try:
        model.compile(device).contact_report()
    except RuntimeError as error:
        require("contact reporting" in str(error), str(error))
    else:
        raise AssertionError("contact reporting was enabled by default")

    for batch in (1, 2):
        world = model.compile(device, solver=physics.AVBD(contact_capacity=8), batch_size=batch, contact_report=True)
        require(world.contact_report() == [], "new world published contacts")
        if batch == 2:
            world.set_rigid_state(box, physics.Pose((4, 3, .125)), instance=1)
        world.submit(.01, substeps=2).wait()
        world.reserve_max_contacts()
        for i in range(batch):
            rows = world.contact_report(i)
            require(len(rows) == 8, "box manifold lost contact points")
            points = set()
            for row in rows:
                require({row.body_a, row.body_b} == {box, floor}, "wrong model handles in box manifold")
                require(row.point_a == row.point_b, "tangent box and plane witnesses differ")
                points.add(tuple(row.point_a))
            x = 2 + 2 * i
            require(len(points) == 8 and points <= {(x + dx, 3 + dy, 0) for dx in (-.5, 0, .5) for dy in (-.25, 0, .25)},
                    "reported box contact points differ from its world-space lower face")
        world.reset([0])
        require(world.contact_report() == [], "reset left stale contact points")
        if batch == 2:
            require(len(world.contact_report(1)) == 8, "reset cleared another instance's report")
        world.set_rigid_state(box, physics.Pose((2, 3, .0625)), linear_velocity=(0, 0, 1))
        world.step(.125, substeps=2)
        require(collision_rows(world)[0][1] == 8 and world.contact_report() == [],
                "report retained contacts from an earlier substep")

    mixed = physics.Model(gravity=(0, 0, 0))
    mesh = geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    sphere = mixed.add_static(physics.Sphere(.05), position=(.2, .5, -.02))
    other = mixed.add_shell(mesh, pose=physics.Pose((3, 0, 0)))
    shell = mixed.add_shell(mesh, thickness=.01)
    mixed.attach_vertex(other, 0, sphere, (2.8, -.5, .02))
    world = mixed.compile(device, contact_report=True)
    with direct.DrawScope(device) as frame:
        world.record(frame, .01)
        frame.submit().wait()
    row, = world.contact_report()
    require((row.body_a, row.body_b) == (shell, sphere), "triangle contact did not retain its model handles")
    require(all(isclose(a, b, abs_tol=1e-6) for a, b in zip(row.point_b, (.2, .5, .03))),
            "rigid surface point is incorrect")
    vertices = read(world.positions(shell))
    for axis in range(3):
        witness = sum(w * vertices[3 * i + axis] for i, w in enumerate((.3, .2, .5)))
        require(isclose(row.point_a[axis], witness, abs_tol=1e-6), "triangle witness differs from solved geometry")
    print("Contact reports passed for batched and cooperative rigid worlds and an attached deformable")


def check_solver_selection(device):
    model = physics.Model(gravity=(0, 0, 0))
    model.add_static(physics.Plane())
    ball = model.add_rigid(physics.Sphere(.1), mass=1, position=(0, 0, 1))
    box = model.add_rigid(physics.Box((.3, .15, .1)), mass=1, position=(3, 0, 1))
    cap = 32
    for batch in (1, 2):
        world = model.compile(device, solver=physics.AVBD(iterations=cap), batch_size=batch)
        require(solver_rows(world) == [(0, 0)] * batch, "new world reported solver work before its first step")
        world.set_rigid_state(ball, physics.Pose((0, 0, .1)))
        world.step(.01)
        require(collision_rows(world)[0][1] == 1 and solver_rows(world)[0] == (0, 1),
                "stationary sphere tangent to the floor failed to converge in one contact sweep")
        world.set_rigid_state(ball, physics.Pose((0, 0, .22)), linear_velocity=(0, 0, -1))
        # At h=.08 the first predicted height is .14 and the second is .06, inside the floor.
        world.step(.16, substeps=2)
        rows = solver_rows(world)
        require(rows[0][0] == 1 and 1 < rows[0][1] < cap and collision_rows(world)[0][1] == 1,
                f"the falling sphere failed to switch solvers on impact: {rows}")
        require(isclose(read(world.pose(ball))[2], .1, abs_tol=1e-6) and rows[1:] == [(2, 0)] * (batch - 1),
                f"contact failed to correct the falling sphere or affected the free environment: {rows}")
        require(read(world.pose(ball))[3:] == (0, 0, 0, 1), "central sphere contact introduced rotation")

        world.set_rigid_state(ball, physics.Pose((0, 0, 1)), linear_velocity=(1, 0, 0))
        if batch == 2:
            world.set_rigid_state(ball, physics.Pose((0, 0, .09)), instance=1)
        world.submit(.01).wait()
        rows = solver_rows(world)
        require(rows[0] == (1, 0) and isclose(read(world.pose(ball))[0], .01, abs_tol=1e-6),
                f"separating the sphere failed to restore free motion: {rows}")
        if batch == 2:
            require(rows[1][0] == 0 and 1 <= rows[1][1] <= cap, f"second environment missed its contact: {rows}")
            world.reset([1])
            require(solver_rows(world) == [(1, 0), (0, 0)], "partial reset cleared the wrong solver counters")

        # Tilt the box by 30 degrees about Y so the upward reaction acts on a single low edge.
        world.set_rigid_state(box, physics.Pose((3, 0, .1), (0, .258819045, 0, .965925826)))
        world.step(.01)
        require(read(world.rigid_velocity(box))[-2] < -.01, "off-centre ground contact failed to rotate the box")

    soft_model = physics.Model(gravity=(0, 0, 0))
    mesh = geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    shell = soft_model.add_shell(mesh)
    soft_model.pin_vertices(shell, [0, 1])
    world = soft_model.compile(device, solver=physics.AVBD(iterations=cap))
    position = world.positions(shell)
    rest = read(position)
    world.step(.01)
    require(solver_rows(world) == [(0, 1)] and read(position) == rest, "resting shell failed to converge in one sweep")
    position.buffer.set_data(position.offset, pack("=9f", *rest[:7], 1.25, 0))
    world.step(.01)
    free, sweeps = solver_rows(world)[0]
    require(free == 0 and 1 < sweeps <= cap and 1 <= read(position)[7] < 1.25,
            f"stretched contact-free shell did not receive elastic corrections: {sweeps} sweeps, {read(position)}")
    print("Solver selection passed for impact, free motion and stationary and strained elastic elements")


def check_schedule_limits(device):
    # Change only inert padding around one active contact. Cross the body and joint
    # limits independently, comparing a single world with the general batch kernel.
    for body_count, joint_count in ((32, 64), (33, 64), (32, 65)):
        model = physics.Model()
        model.add_static(physics.Plane())
        ball = model.add_rigid(physics.Sphere(.1), mass=1, position=(0, 0, .099))
        for i in range(2, body_count):
            model.add_static(physics.Sphere(.1), position=(i, 0, 5))
        passive = physics.JointSettings(stiffness=0, damping=0, angular_stiffness=0, angular_damping=0)
        for _ in range(joint_count):
            model.add_joint(physics.JointType.HINGE, None, ball, anchor=(0, 0, .099), settings=passive)
        single = model.compile(device)
        batch = model.compile(device, batch_size=2)
        single.step(1 / 240, substeps=2)
        batch.step(1 / 240, substeps=2)
        for actual, reference in zip(world_snapshot(single), world_snapshot(batch)):
            require(all(isclose(a, b, rel_tol=.001, abs_tol=.0002) for a, b in zip(actual, reference)),
                    f"schedule boundary changed physics at {body_count} bodies, {joint_count} joints")
        require(collision_rows(single)[0] == collision_rows(batch)[0], "schedule boundary changed contact counts")
    print("Schedule limits passed at 32/33 bodies and 64/65 joints")


def check_busy_worlds(device):
    rigid = physics.Model()
    rigid.add_static(physics.Plane())
    for level in range(2):
        for stack in range(24):
            rigid.add_rigid(physics.Sphere(.1), mass=.5, position=(.5 * stack, 0, .099 + .198 * level))

    mixed = physics.Model()
    side = 7
    vertices = [(x * .1, y * .1, .1) for y in range(side) for x in range(side)]
    faces = [(i, i + 1, i + side + 1) for i in range(side * (side - 1)) if i % side < side - 1]
    faces += [(a, c, a + side) for a, _, c in faces]
    patch = mixed.add_shell(geom.TriangleMesh(vertices, faces), thickness=.005)
    mixed.pin_vertices(patch, [0, side - 1])
    ball = mixed.add_rigid(physics.Sphere(.1), mass=1, position=(.3, .3, .195))
    mixed.add_joint(physics.JointType.HINGE, None, ball, anchor=(.3, .3, .195), axis=(0, 1, 0))
    mixed.attach_vertex(patch, 3 * side + 3, ball, (0, 0, -.095))
    mixed.add_static(physics.Plane(), position=(0, 0, .098))
    mixed.add_solid([(1, 0, .095), (1.1, 0, .095), (1, .1, .095), (1, 0, .2)], [(0, 1, 2, 3)])

    def penetration(world):
        poses = read(world.pose_tensor.view)
        lower = [poses[7 * i + 2] for i in range(1, 25)]
        upper = [poses[7 * i + 2] for i in range(25, 49)]
        return max(max(.1 - lo, .2 - (hi - lo), 0) for lo, hi in zip(lower, upper))

    def drift(world):
        return hypot(*(x - a for x, a in zip(read(world.pose(ball)), (.3, .3, .195))))

    for model, broad_phase in ((rigid, True), (rigid, False), (mixed, True)):
        single = model.compile(device, solver=physics.AVBD(contact_capacity=1, broad_phase=broad_phase), contact_report=True)
        reference = model.compile(device, batch_size=2, solver=physics.AVBD(broad_phase=broad_phase), contact_report=True)
        initial = world_snapshot(single)
        single.submit(1 / 240, substeps=2).wait()
        require(collision_rows(single)[0][3] == 1 and world_snapshot(single) == initial and not single.contact_report(),
                "busy-world overflow did not roll back")
        single.reserve_max_contacts()
        for tick in range(12):
            if tick == 0:
                frame = device.draw_context()
                single.record(frame, 1 / 240, substeps=2)
                frame.submit().wait()
            else:
                single.step(1 / 240, substeps=2)
            reference.step(1 / 240, substeps=2)
            require(collision_rows(single)[0] == collision_rows(reference)[0], "busy-world contact counts differ")
            require(solver_rows(single)[0] == solver_rows(reference)[0], "busy-world sweep counts differ")
            for a, b in zip(world_snapshot(single), world_snapshot(reference)):
                require(all(isclose(x, y, rel_tol=.001, abs_tol=.0002) for x, y in zip(a, b)),
                        "busy-world positions, poses, joint readings or forces differ")
            error = penetration if model is rigid else drift
            require(abs(error(single) - error(reference)) < .0002, "stack penetration or hinge drift changed")
            report, expected = single.contact_report(), reference.contact_report()
            require(len(report) == len(expected), "busy-world contact reports differ in length")
            for a, b in zip(report, expected):
                require((a.body_a, a.body_b) == (b.body_a, b.body_b) and
                        all(isclose(x, y, abs_tol=.0002) for x, y in zip((*a.point_a, *a.point_b), (*b.point_a, *b.point_b))),
                        "busy-world contact order or witnesses differ")
    print("Busy-world rigid stacks, mixed shell/solid contacts, attachments, joint and rollback passed")


def check_kinematic_targets(device):
    model = physics.Model(gravity=(0, 0, 0))
    floor = model.add_kinematic(physics.Plane(), position=(0, 0, -2))
    model.add_rigid(physics.Sphere(.1), mass=1, position=(0, 0, .09))
    tool = model.add_kinematic(physics.Sphere(.1), position=(3, 0, 0))
    driven = model.add_rigid(physics.Sphere(.1), mass=1, position=(1, 0, .09))
    passive = physics.JointSettings(stiffness=0, damping=0, angular_stiffness=0, angular_damping=0)
    hinge = model.add_joint(physics.JointType.HINGE, None, driven, anchor=(1, 0, .09), settings=passive)
    model.add_motor(hinge, max_effort=1)
    for batch in (1, 2):
        world = model.compile(device, batch_size=batch, solver=physics.AVBD(contact_capacity=1))
        reference = model.compile(device, batch_size=batch)
        require(world.kinematic_bodies == [floor, tool], "target order must skip dynamic bodies")
        shape = (batch, 2, 7)
        source = tensor.Tensor(device, shape, host_visible=True)
        poses = tensor.Tensor(device, shape, host_visible=True)
        coords, speeds = [], []
        for env in range(batch):
            for body, pos, linear, angular in (
                (floor, (0, 0, -.25 * env), (.25, 0, 0), (0, 0, 0)),
                (tool, (3 + env, 2, 0), (0, -.5, 1), (0, 0, .5)),
            ):
                coords.extend((*pos, 0, 0, 0, 2))
                speeds.extend((*linear, *angular))
                reference.set_kinematic_pose(body, physics.Pose(pos), linear, angular, instance=env)
        source.view.buffer.set_data(0, pack(f"={len(coords)}f", *coords))

        def velocity_view():
            velocities = tensor.Tensor(device, (batch, 2, 2, 3), host_visible=True)
            velocities.view.buffer.set_data(0, pack(f"={len(speeds)}f", *speeds))
            return velocities.view

        target = physics.KinematicTargets(poses.view, velocity_view())
        inputs = tensor.input("poses", shape)
        producer = tensor.compile(device, [inputs], [inputs])
        initial = world_snapshot(world)
        with direct.DrawScope(device) as frame:
            producer.record(frame, [source.view], [poses.view])
            world.record(frame, 1 / 120, substeps=2, kinematic_targets=target)
            frame.submit().wait()
        require(world_snapshot(world) == initial and collision_rows(world)[0][3] == 1,
                "overflow must restore poses supplied by the GPU")
        require(read(world.rigid_velocity(tool)) == (0.,) * 7,
                "overflow must restore prescribed velocities")
        # Retry through the blocking path, then use the persisted state through submit.
        world.step(1 / 120, substeps=2, kinematic_targets=target)
        reference.step(1 / 120, substeps=2)
        for _ in range(2):
            require(world_snapshot(world) == world_snapshot(reference),
                    "GPU targets must match the host setter before the first substep")
            for env in range(batch):
                for body in (floor, tool):
                    require(read(world.rigid_velocity(body, env)) == read(reference.rigid_velocity(body, env)),
                            "GPU target did not preserve world-space velocities")
            world.submit(1 / 120).wait()
            reference.step(1 / 120)
        # A bad target cannot contaminate other bodies or environments.
        coords[:7] = [0., 0., -1., 0., 0., 0., 0.]
        coords[7] = 5.
        poses.view.buffer.set_data(0, pack(f"={len(coords)}f", *coords))
        world.submit(1 / 120, kinematic_targets=target).wait()
        require(read(world.pose(floor))[2] == 0. and read(world.pose(tool))[0] == 5.,
                "an invalid quaternion must skip only that target")
        try:
            world.submit(1 / 120, kinematic_targets=physics.KinematicTargets(target.velocities, poses.view))
        except ValueError:
            pass
        else:
            raise AssertionError("kinematic inputs accepted swapped tensor shapes")
        # Even the target pass must be discarded if a later motor binding is
        # rejected. Submit the same frame after catching the validation error.
        initial = world_snapshot(reference)
        buffer = device.allocate_buffer(batch * 4, usage=direct.BufferUsageFlag.VERTICES)
        invalid_commands = tensor.TensorView(buffer, (batch, 1))
        with direct.DrawScope(device) as frame:
            try:
                reference.record(frame, 1 / 120, commands=invalid_commands, kinematic_targets=target)
            except ValueError as error:
                require("storage buffers" in str(error), str(error))
            else:
                raise AssertionError("motor input accepted a vertex-only buffer")
            frame.submit().wait()
        require(world_snapshot(reference) == initial, "rejected motor input left partial kinematic updates")
    print("Kinematic targets passed: GPU producers, both schedules, rollback, replay and persistence")


def check_state_binding(device):
    model = physics.Model(gravity=(0, 0, 0))
    model.add_static(physics.Plane(), position=(0, 0, -2))
    ball = model.add_rigid(physics.Sphere(.2), mass=1, position=(0, 0, 2))
    mesh = geom.TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    model.add_shell(mesh)
    batch = 3
    world = model.compile(device, batch_size=batch)
    live = world.bind_state(name_prefix="actual/")
    initial = model.initial_state(batch)
    inputs = model.state_inputs(batch)
    require(isinstance(live.state, physics.CoupledState), "missing named coupled state")
    require([v.shape for v in live.state] == [v.shape for v in inputs], "live/functional state shapes disagree")
    outputs = [tensor.Tensor(device, field.shape, host_visible=True) for field in inputs]
    views = [t.view for t in outputs]
    tensor.compile(device, [], initial).run(device, [], views)
    expected = [read(view) for view in views]
    host = physics.initial_values(model, batch)
    require(all(a == tuple(b.flat) for a, b in zip(expected, host)), "host and symbolic initial states differ")
    copy = tensor.compile(device, live.inputs, live.state)
    copy.run(device, live.views, views)
    require([read(view) for view in views] == expected, "named rest state differs from world reset")
    world.set_rigid_state(ball, physics.Pose((4, 5, 6), (0, 0, 1, 0)), (1, 2, 3), (7, 8, 9), instance=2)
    copy.run(device, live.views, views)
    values = physics.CoupledState(*(read(view) for view in views))
    require(values.origin[-3:] == (4, 5, 6) and values.orientation[-4:] == (0, 0, 1, 0)
            and values.linear_velocity[-3:] == (1, 2, 3) and values.angular_velocity[-3:] == (7, 8, 9),
            "world state binding mixed entities, environments or pose/velocity components")
    other = model.compile(device, batch_size=batch).bind_state(name_prefix="reference/")
    delta = live.state.origin - other.state.origin
    compare = tensor.compile(device, live.inputs + other.inputs, [delta])
    compare.run(device, live.views + other.views, [views[0]])
    require(read(views[0])[-3:] == (4, 5, 4), "binding two worlds lost distinct state")
    print("Named state passed: live GPU binding, functional inputs and initial values")


def check_forward(device):
    radius = .14
    lower, upper = -.4, 1.15
    model = physics.Model()
    ball = model.add_rigid(physics.Sphere(radius), mass=.45, position=(.5, 0, .48))
    model.add_static(physics.Plane())
    hinge = model.add_joint(physics.JointType.HINGE, None, ball, anchor=(0, 0, .48), axis=(0, 1, 0),
                            limits=(lower, upper),
                            settings=physics.JointSettings(angular_stiffness=900, angular_damping=10))
    model.add_motor(hinge, max_effort=6)
    world = model.compile(device, solver=physics.AVBD(iterations=12), batch_size=2)

    def snapshot(instance):
        return (read(world.pose(ball, instance)), read(world.rigid_velocity(ball, instance)),
                read(world.joint_state(hinge, instance)))

    def step():
        world.step(1 / 30, substeps=12)

    def error(a, b):
        return max(abs(x - y) for group_a, group_b in zip(a, b) for x, y in zip(group_a, group_b))

    def drive():
        world.set_motor_commands([.55], instance=0)
        trace = []
        stops = []
        for frame in range(150):
            step()
            for instance, history in enumerate((trace, stops)):
                pose, velocity, joint = snapshot(instance)
                require(all(isfinite(value) for value in (*pose, *velocity, *joint)),
                        f"non-finite arm state in environment {instance} at frame {frame}")
                require(abs(hypot(*pose[3:]) - 1) < 1e-4, f"non-unit orientation at frame {frame}")
                require(lower - .18 < joint[0] < upper + .03,
                        f"hinge exceeded its compliant limit at frame {frame}: {joint[0]:.6f} rad")
                require(pose[2] >= radius - .02, f"arm penetrated the floor at frame {frame}: z={pose[2]:.6f} m")
                history.append((pose, velocity, joint))

        # Hold contact and the compliant lower stop for the last simulated second.
        for history in (trace, stops):
            require(max(hypot(*velocity[:3]) for _, velocity, _ in history[-30:]) < .02,
                    "arm failed to settle below .02 m/s in the final second")
            require(max(abs(joint[1]) for _, _, joint in history[-30:]) < .03,
                    "hinge failed to settle below .03 rad/s in the final second")
        require(all(abs(pose[2] - radius) < .002 for pose, _, _ in trace[-30:]),
                "driven arm did not remain in floor contact")
        require(all(lower - .065 < joint[0] < lower + .01 for _, _, joint in stops[-30:]),
                "reverse-driven arm did not remain near the lower joint stop")
        return trace

    rest = snapshot(0)
    step()
    passive_step = snapshot(0)
    world.reset()
    world.set_motor_commands([-1], instance=1)
    first = drive()
    other = snapshot(1)
    world.reset([0])
    require(error(snapshot(0), rest) <= 1e-7, "partial reset did not restore the original arm state")
    require(snapshot(1) == other, "partial reset changed the other environment")
    step()
    require(error(snapshot(0), passive_step) <= 1e-6, "partial reset retained the previous motor command")
    world.reset([0])
    replay = drive()
    replay_error = max(error(a, b) for a, b in zip(first, replay))
    require(replay_error <= 2e-5, f"maximum reset and replay error {replay_error:.3g} exceeds 2e-5")
    print(f"Forward physics passed: 5 s runs, sustained floor contact and joint stop, replay error {replay_error:.3g}")

    readings = read(world.joint_tensor.view)
    require(readings == (*snapshot(0)[2], *snapshot(1)[2]), "joint tensor disagrees with scalar joint readings")
    forces = read(world.contact_force_tensor.view)
    require(forces[2] > 1. and all(abs(a + b) < 1e-5 for a, b in zip(forces[:3], forces[3:6])),
            f"the ball and floor must report equal and opposite forces: {forces[:6]}")
    require(forces[6:] == (0.,) * 6, "one world's contacts leaked into the other")
    world.reset()
    require(read(world.contact_force_tensor.view) == (0.,) * 12, "reset left stale contact forces")

    readings = tensor.input("joints", (2, 1, 2))
    targets = tensor.input("targets", (2, 1))
    policy = tensor.compile(device, [readings, targets], [targets - readings[:, :, 0]])
    setpoints = tensor.Tensor(device, (2, 1), host_visible=True)
    setpoints.view.buffer.set_data(0, pack("=2f", .55, -.9))
    commands = tensor.Tensor(device, (2, 1), host_visible=True)
    with direct.DrawScope(device) as frame:
        for _ in range(2):
            policy.record(frame, [world.joint_tensor.view, setpoints.view], [commands.view])
            world.record(frame, 1 / 30, substeps=12, commands=commands.view)
        frame.submit().wait()
    actual = read(commands.view)
    require(actual[0] < .53 and actual[1] > -.88, f"policy did not read the previous GPU step: {actual}")
    require(snapshot(0)[2][0] > .08 and snapshot(1)[2][0] < -.08, "tensor commands did not drive both environments")
    world.step(1 / 30, substeps=12, commands=commands.view)
    require(snapshot(0)[2][0] > .14, "synchronous step did not advance with tensor commands")
    print("Batched Vulkan joint feedback and contact forces passed")


MOTOR = .65
FRICTION = 1.


def check_traction(label, response, distance, angle, gradients):
    frictionless, _ = response(MOTOR, 0.)
    require(angle > .01 and distance - float(frictionless) > .0004,
            f"{label}: the motor did not drive the cart through floor friction")
    delta = .002
    motor_difference = float(response(MOTOR + delta, FRICTION)[0]) - float(response(MOTOR - delta, FRICTION)[0])
    friction_difference = float(response(MOTOR, FRICTION + delta)[0]) - float(response(MOTOR, FRICTION - delta)[0])
    print(f"{label}: chassis travel {distance:.6f} m, powered hinge angle {angle:.6f} rad")
    for name, actual, difference in zip(("motor", "friction"), gradients, (motor_difference, friction_difference)):
        expected = difference / (2 * delta)
        require(min(abs(actual), abs(expected)) > 1e-5 and isclose(actual, expected, rel_tol=.06, abs_tol=2e-6),
                f"{label}: {name} gradient {actual:.6g} disagrees with finite difference {expected:.6g}")
        print(f"  {name} gradient {actual:.6g}, finite difference {expected:.6g}")


def check_torch(rollout, rest, steps, ordinal, label):
    import torch

    rollout = rollout.as_torch()
    place = torch.device("cpu" if ordinal is None else f"cuda:{ordinal}")
    stream = nullcontext() if ordinal is None else torch.cuda.stream(torch.cuda.Stream(device=place))
    with stream:
        origins = torch.tensor([pose.position for pose in rest], dtype=torch.float32, device=place)[:, None]
        orientations = origins.new_tensor([pose.orientation for pose in rest])[:, None]
        initial = origins, orientations, torch.zeros_like(origins), torch.zeros_like(origins)

        def response(motor, friction):
            command = torch.as_tensor(motor, dtype=torch.float32, device=place).expand(steps, 1, 1)
            scale = torch.as_tensor(friction, dtype=torch.float32, device=place)
            final, (distance, angle) = rollout(initial, command, (scale,))
            require(all(value.device == place for value in (*final, distance, angle)),
                    f"{label}: rollout outputs must be on {place}")
            return distance[-1], angle[-1]

        motor = origins.new_tensor(MOTOR).requires_grad_()
        friction = origins.new_tensor(FRICTION).requires_grad_()
        distance, angle = response(motor, friction)
        gradients = torch.autograd.grad(distance, (motor, friction))
        require(all(value.device == place for value in gradients), f"{label}: gradients must be on {place}")
        with torch.no_grad():
            check_traction(label, response, distance.item(), angle.item(), tuple(value.item() for value in gradients))


def check_tensorflow(rollout, rest, steps, ordinal, label):
    import tensorflow as tf

    rollout = rollout.as_tensorflow()
    place = "CPU:0" if ordinal is None else f"GPU:{ordinal}"
    with tf.device(f"/{place}"):
        origins = tf.constant([pose.position for pose in rest], dtype=tf.float32)[:, None]
        orientations = tf.constant([pose.orientation for pose in rest], dtype=tf.float32)[:, None]
        initial = origins, orientations, tf.zeros_like(origins), tf.zeros_like(origins)

        def response(motor, friction):
            command = tf.broadcast_to(tf.convert_to_tensor(motor, dtype=tf.float32), (steps, 1, 1))
            scale = tf.convert_to_tensor(friction, dtype=tf.float32)
            final, (distance, angle) = rollout(initial, command, (scale,))
            require(all(value.device.endswith(place) for value in (*final, distance, angle)),
                    f"{label}: rollout outputs must be on {place}")
            return distance[-1], angle[-1]

        motor, friction = tf.constant(MOTOR, dtype=tf.float32), tf.constant(FRICTION, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch((motor, friction))
            distance, angle = response(motor, friction)
        gradients = tape.gradient(distance, (motor, friction))
        require(all(value is not None and value.device.endswith(place) for value in gradients),
                f"{label}: both gradients must be on {place}")
        check_traction(label, response, float(distance), float(angle), tuple(map(float, gradients)))


def coupled_rollout(device, cuda, use_sdf):
    model = physics.Model(gravity=(0, 0, 0))
    contact = physics.ContactMaterial(friction=.65)
    if use_sdf:
        origin = (.012, -.006, .072)
        proxy = geom.PolygonMesh.cuboid(.19, .17, .16)
        field = geom.SignedDistanceField.from_mesh(proxy, voxel_size=.017, padding=.05)
        rigid = model.add_rigid(physics.SDFCollider(field), position=origin, contact=contact,
                                mass_properties=physics.MassProperties.from_mesh(proxy, .4))
        material = physics.ElasticMaterial(density=1800, young_modulus=7500)
        vertices = [(-.11, -.1, -.12), (.11, -.1, -.12), (0, .1, -.12), (0, 0, 0)]
        soft = model.add_solid(vertices, [(0, 1, 2, 3)], material, contact=contact)
    else:
        origin = (.008, -.012, .125)
        rigid = model.add_rigid(physics.Sphere(.13), mass=.4, position=origin, contact=contact)
        vertices = [(-.12, -.105, 0), (.12, -.105, 0), (.12, .105, 0), (-.12, .105, 0), (0, 0, 0)]
        mesh = geom.TriangleMesh(vertices, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
        material = physics.ElasticMaterial(density=1800, young_modulus=35000)
        soft = model.add_shell(mesh, material, thickness=.018, contact=contact)
    free = len(vertices) - 1
    model.pin_vertices(soft, list(range(free)))
    drive = model.add_joint(physics.JointType.SLIDER, None, rigid, anchor=origin, axis=(1, 0, 0),
                            settings=physics.JointSettings(stiffness=0, damping=0, angular_stiffness=0, angular_damping=0))
    model.add_motor(drive, max_effort=.8)

    state = model.state_inputs(batch_size=2)
    command = tensor.input("command", (1, 2))
    elasticity = tensor.input("elasticity", (2,))
    friction = tensor.input("friction", ())
    following = model.step_state(state, command, 1 / 600, elasticity_scale=elasticity, friction_scale=friction,
                                   contact=physics.RigidContactSettings(stiffness=3500, damping=15))
    rollout = tensor.compile_rollout(device, state, command, following, parameters=(elasticity, friction),
                                    checkpoint_interval=6, cuda_shared=cuda)
    pose, = model.rigid_rest_poses
    zero = [(0., 0., 0.)] * 2
    initial = ([(pose.position,) * 2], [(pose.orientation,) * 2], [[(.3, 0, -.15), (.15, 0, -.15)]], [zero],
               [[position] * 2 for position in model.deformable_rest_positions], [zero for _ in vertices])
    return rollout, initial, free


def check_coupled(device, framework, ordinal, use_sdf):
    label = f"{framework} {'CUDA' if ordinal is not None else 'CPU'} {'solid/SDF' if use_sdf else 'shell/sphere'}"
    rollout, initial, free = coupled_rollout(device, ordinal is not None, use_sdf)
    arguments = (.34, (1., 1.), 1.)

    def compare(response, result, gradients):
        for i in range(free):
            actual = tuple(float(component) for component in result[4][i, 0])
            require(all(isclose(a, b, abs_tol=1e-7) for a, b in zip(actual, initial[4][i][0])),
                    f"{label}: pinned vertex moved")
        require(float(result[2][0, 0, 2]) > .1 and float(result[4][free, 0, 2]) < -.005,
                f"{label}: expected the rigid body to rebound and push the free vertex downward")
        require(abs(float(gradients[1][1])) < 1e-7, f"{label}: elasticity gradient leaked between environments")
        values = tuple(float(value) for value in (gradients[0], gradients[1][0], gradients[2]))
        motor, elastic, friction = arguments
        delta = .01
        estimates = ((float(response(motor + delta, elastic, friction)[0]) -
                      float(response(motor - delta, elastic, friction)[0])) / (2 * delta),
                     (float(response(motor, (elastic[0] + delta, 1.), friction)[0]) -
                      float(response(motor, (elastic[0] - delta, 1.), friction)[0])) / (2 * delta),
                     (float(response(motor, elastic, friction + delta)[0]) -
                      float(response(motor, elastic, friction - delta)[0])) / (2 * delta))
        print(f"{label}: coupled rebound and deformation passed")
        for name, value, estimate in zip(("motor", "elasticity", "friction"), values, estimates):
            require(min(abs(value), abs(estimate)) > 1e-5 and isclose(value, estimate, rel_tol=.06, abs_tol=1e-5),
                    f"{label}: {name} gradient {value:.6g} disagrees with finite difference {estimate:.6g}")
            print(f"  {name} gradient {value:.6g}, finite difference {estimate:.6g}")

    if framework == "torch":
        import torch

        run = rollout.as_torch()
        place = torch.device("cpu" if ordinal is None else f"cuda:{ordinal}")
        stream = nullcontext() if ordinal is None else torch.cuda.stream(torch.cuda.Stream(device=place))
        with stream:
            def convert(value):
                return torch.as_tensor(value, device=place, dtype=torch.float32)

            state = tuple(map(convert, initial))

            def evaluate(motor, elasticity, friction):
                actions = convert(motor).expand(24, 1, 2)
                final, _ = run(state, actions, (convert(elasticity), convert(friction)))
                require(all(value.device == place for value in final), f"{label}: rollout outputs must be on {place}")
                return final[2][0, 0, 0] + .1 * final[5][free, 0, 2], final

            values = tuple(convert(value).requires_grad_() for value in arguments)
            loss, result = evaluate(*values)
            gradients = torch.autograd.grad(loss, values)
            require(all(value.device == place for value in gradients), f"{label}: gradients must be on {place}")
            with torch.no_grad():
                compare(evaluate, tuple(value.detach() for value in result), gradients)
    else:
        import tensorflow as tf

        run = rollout.as_tensorflow()
        place = "CPU:0" if ordinal is None else f"GPU:{ordinal}"
        with tf.device(f"/{place}"):
            def convert(value):
                return tf.convert_to_tensor(value, dtype=tf.float32)

            state = tuple(map(convert, initial))

            def evaluate(motor, elasticity, friction):
                actions = tf.broadcast_to(convert(motor), (24, 1, 2))
                final, _ = run(state, actions, (convert(elasticity), convert(friction)))
                require(all(value.device.endswith(place) for value in final), f"{label}: rollout outputs must be on {place}")
                return final[2][0, 0, 0] + .1 * final[5][free, 0, 2], final

            values = tuple(map(convert, arguments))
            with tf.GradientTape() as tape:
                tape.watch(values)
                loss, result = evaluate(*values)
            gradients = tape.gradient(loss, values)
            require(all(value is not None and value.device.endswith(place) for value in gradients),
                    f"{label}: gradients must be on {place}")
            compare(evaluate, result, gradients)


def check_cuda_feedback(device, framework, ordinal):
    model = physics.Model()
    ball = model.add_rigid(physics.Sphere(.1), mass=.4, position=(0, 0, .10))
    model.add_static(physics.Plane())
    joint = model.add_joint(physics.JointType.SLIDER, None, ball, anchor=(0, 0, .10), axis=(1, 0, 0))
    model.add_motor(joint, max_effort=6)
    world = model.compile(device, batch_size=2, cuda_shared=True)
    commands = tensor.Tensor(device, (2, 1), cuda_shared=True)
    joint_data, contacts = world.joint_tensor, world.contact_force_tensor

    if framework == "torch":
        import torch

        place = torch.device(f"cuda:{ordinal}")
        stream = torch.cuda.Stream(device=place)
        with torch.cuda.stream(stream):
            targets = torch.tensor([[.75], [-.75]], device=place)

            def read_cuda(storage):
                with storage.external_access(stream=stream.cuda_stream) as source:
                    return torch.from_dlpack(source).clone()

            for _ in range(6):
                current, force = read_cuda(joint_data), read_cuda(contacts)
                with commands.external_access(stream=stream.cuda_stream) as output:
                    torch.from_dlpack(output).copy_(targets - current[:, :, 0] - .01 * force[:, :1, 0])
                submission = world.submit(1 / 60, substeps=6, commands=commands.view)
            final, force = read_cuda(joint_data), read_cuda(contacts)
        stream.synchronize()
    else:
        import tensorflow as tf

        with tf.device(f"/GPU:{ordinal}"):
            targets = tf.constant([[.75], [-.75]], dtype=tf.float32)

            def read_cuda(storage):
                value = tf.raw_ops.Empty(shape=storage.view.shape, dtype=tf.float32, init=False)
                with storage.external_access() as source:
                    source.copy_to_dlpack(tf.experimental.dlpack.to_dlpack(value))
                return value

            for _ in range(6):
                current, force = read_cuda(joint_data), read_cuda(contacts)
                action = targets - current[:, :, 0] - .01 * force[:, :1, 0]
                with commands.external_access() as output:
                    output.copy_from_dlpack(tf.experimental.dlpack.to_dlpack(action))
                submission = world.submit(1 / 60, substeps=6, commands=commands.view)
            final, force = read_cuda(joint_data), read_cuda(contacts)

    submission.wait()
    first, second = float(final[0, 0, 0]), float(final[1, 0, 0])
    require(first > .01 and second < -.01,
            f"{framework}: CUDA commands failed to move the sliders in opposite directions: {first:.6f}, {second:.6f}")
    require(float(force[0, 0, 2]) > 1. and abs(float(force[0, 0, 2] + force[0, 1, 2])) < 1e-4,
            f"{framework}: CUDA observation missed the support force and floor reaction")
    print(f"{framework} CUDA: batched headless feedback and contact forces passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("forward", "torch", "tensorflow"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--adapter", default="", help="Vulkan adapter UUID")
    args = parser.parse_args()
    if args.cuda and args.case == "forward":
        parser.error("--cuda requires torch or tensorflow; use --adapter to select a Vulkan device for forward physics")
    device = direct.Device(graphics=args.case == "forward", validation=True, adapter=args.adapter)
    if args.case == "forward":
        check_state_binding(device)
        check_forward(device)
        check_collision_search(device)
        check_collision_overflow(device)
        check_contact_report(device)
        check_single_rigid_world(device)
        check_solver_selection(device)
        check_schedule_limits(device)
        check_busy_worlds(device)
        check_kinematic_targets(device)
        return

    ordinal = device.cuda_sharing.device_index if args.cuda else None
    if args.cuda and ordinal is None:
        raise RuntimeError(device.cuda_sharing.unavailable_reason)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samples"))
    from articulated_wheel import STEPS, cart, make_rollout

    check = check_torch if args.case == "torch" else check_tensorflow
    if args.cuda:
        check_cuda_feedback(device, args.case, ordinal)
    for use_sdf in (False, True):
        label = f"{args.case} {'CUDA' if args.cuda else 'CPU'} with {'SDF' if use_sdf else 'analytic'} contact"
        model = cart(use_sdf)
        rollout = make_rollout(device, model, cuda_shared=args.cuda)
        check(rollout, model.rigid_rest_poses, STEPS, ordinal, label)
        check_coupled(device, args.case, ordinal, use_sdf)


if __name__ == "__main__":
    main()
