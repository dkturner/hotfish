# Drop a sphere onto a plane

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

A @ref hotfish::physics::Model describes bodies, rest geometry and constraints.
Compiling it creates a @ref hotfish::physics::World with its own simulation
state. Start with a sphere falling under gravity, then read its height from
the GPU. Include `<hotfish/physics.hpp>`, `<array>` and `<iostream>`. Place
the following blocks in `main()`.

## Set up the rest state

```cpp
using namespace hotfish;
using namespace hotfish::physics;
auto device = Device::create();
Model model;
model.addStatic(Plane{});
auto ball = model.addRigid(Sphere{0.25f}, 1.0f, Pose{{0, 0, 1}});
auto world = model.compile(*device);
```

The identity plane bounds the solid below Z = 0. The sphere starts with its
center one metre above the plane. Its radius is 0.25 m and its mass is 1 kg.
The model computes the inertia from the collider and mass. Keep the returned
body handle to identify its pose in the compiled world.

## Advance time and measure the height

```cpp
auto height = [&] {
    auto region = world->pose(ball).region();
    std::array<float, 7> pose;
    region.buffer->getData(region.byteOffset,
                           reinterpret_cast<char*>(pose.data()), sizeof(pose));
    return pose[2];
};
std::cout << "Initial height: " << height() << '\n';
for (int i = 0; i < 60; ++i)
    world->step(1.0f / 60, 4);
std::cout << "Height after one second: " << height() << '\n';
world->reset();
std::cout << "Reset height: " << height() << '\n';
```

Each call advances 1/60 second in four equal substeps. The center falls from
1 m and comes to rest near the radius above the floor. Reset restores the
initial height. The pose view packs XYZ followed by an XYZW quaternion.
Read from its byte offset because different bodies occupy different slices
of the same allocation.

## Read contact points

In Python, enable reporting for a compiled world with `contact_report=True`.

```python
world = model.compile(device, contact_report=True)
world.step(1 / 60, substeps=4)
for contact in world.contact_report(instance=0):
    print(contact.body_a, contact.point_a, contact.body_b, contact.point_b)
```

Each row pairs the original model handles with their respective world-space
XYZ coordinates in metres. A box resting on a floor can produce several rows
for that pair. The report contains the collision points used by the final
substep, evaluated on the solved geometry. Point attachments are excluded.
Reset clears the selected instances, and a rolled-back step clears the batch.
After asynchronous submission, wait for the submission or frame to finish
before reading. In C++, use `model.compileWithContactReport(*device)`
and read `world->contactReport()`.

## Add constraints or simulate several environments

Declare a hinge or slider with `addJoint` before compiling. Give the joint a
world-space rest anchor and axis, then call `addMotor` to assign an actuator.
On the compiled world, `setMotorCommands` takes one normalized command per
motor. Inspect `jointState` after stepping to read the coordinate and rate.
For a deformable surface, supply an indexed rest mesh to `addShell`, pin
vertices on the model, and read the updated vertices through `world->positions`.

For a solid, pass rest vertices and tetrahedron indices to `addSolid`.
This example uses a soft, damped material and swept contact against the
plane declared above. Recompile after adding the solid.

```cpp
std::array<Vec3, 4> rest{{{1,0,.05f}, {1.1f,0,.05f}, {1,.1f,.05f}, {1,0,.15f}}};
std::array<Tetrahedron, 1> cells{{{0,1,2,3}}};
auto jelly = model.addSolid(rest, cells, ElasticMaterial{
    .youngModulus = 2000, .poissonRatio = .42f,
    .law = ElasticLaw::StableNeoHookean, .damping = .002f});
auto solids = model.compile(*device, AVBD{.continuous = true, .softContactDistance = .001f});
solids->step(1.f / 60, 8);
auto vertices = solids->positions(jelly);
```

A positive `softContactDistance` enables deformable pair contact.
Set `selfContact` to include nonincident features on the same body.
For a large single world, `multiWorkgroup` distributes independent
vertex updates across workgroups.

To simulate several independent copies of the setup, supply a batch size to
`compile` and an instance index to `pose` or `setMotorCommands`. GPU-generated
commands can go directly into `step` or `record` as a packed float32 view
shaped `{batch, motors}`. Use `world->record(*frame, dt, substeps)` before a
draw that consumes a deformable's positions. This keeps the simulation and
rendering in GPU order without a host read per frame.

An animation program can prescribe several kinematic bodies in GPU order.
Pass `StepInputs{commands, KinematicTargets{poses, velocities}}` to
`world->recordWithInputs(*frame, dt, substeps, inputs)`, where `commands`
can be `std::nullopt`. The two packed float32 views use shapes
`{batch, kinematicBodies, 7}` and `{batch, kinematicBodies, 2, 3}`.
The body rows follow `world->kinematicBodies()`. Each target holds the
XYZ origin, XYZW orientation, world linear velocity and world angular
velocity. Targets apply once before the first substep. Use `stepWithInputs`
or `submitWithInputs` for headless simulation.

For differentiable dynamics, `Model::rigidStep` and `Model::coupledStep`
build expressions from their input state. Compile them with the
[tensor API](tensor.md) when you need gradients of a trajectory.
