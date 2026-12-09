.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Physics
=======

A `physics.Model` declares rigid bodies, deformable rest meshes and
attachments. `compile()` builds a snapshot on a Vulkan device. The
resulting `World` owns the simulation state for each environment.

.. code-block:: python

   from hotfish import physics

   model = physics.Model(gravity=(0, 0, -9.81))
   material = physics.ElasticMaterial(density=1000, young_modulus=700_000, poisson_ratio=.3)
   cloth = model.add_shell(
       patch,  # geom.TriangleMesh
       material=material,
       thickness=.002,
       contact=physics.ContactMaterial(friction=.4),
   )
   model.pin_vertices(cloth, corners)
   box = model.add_rigid(
       physics.Box(size=(.31, .24, .18)), mass=.25, position=(.12, .07, .24),
       contact=physics.ContactMaterial(friction=.45),
   )

   world = model.compile(device, solver=physics.AVBD(iterations=8), batch_size=4)
   world.step(dt=1 / 60, substeps=4)
   cloth_positions = world.positions(cloth, instance=0)  # packed (N, 3)
   box_pose = world.pose(box, instance=0)                # (x, y, z, qx, qy, qz, qw)

Lengths are in metres, time in seconds, mass in kilograms, density in
kg/m³ and Young's modulus in pascals. `Pose.position` is the body-frame
origin. Inertia is about the body's centre of mass, expressed in its
local axes. Box sizes are full side lengths. A `Plane` has its solid
half space below local Z = 0.

`ElasticMaterial` supplies density, Young's modulus, and Poisson's ratio
for both shells and solids. `add_shell()` takes a uniform thickness
in metres, defaulting to `0.001`, and uses triangular plane-stress membrane
elements and dihedral bending hinges. `add_solid(vertices, tetrahedra, material)`
uses tetrahedral elastic elements and extracts their boundary faces for contact.
`pin_vertices()` fixes selected vertices at their initial
world positions. `attach_vertex(soft, index, rigid, local_point)` makes
a two-way point attachment. Contact friction is the geometric mean of
the materials' coefficients.

SDF colliders
-------------

An SDF collider stores one body-local signed distance grid. The world
reuses its upload across instances of the same collider. Give the
grid positive padding beyond the requested contact margin on every
side. A world culls samples outside the padded grid bounds. Contact uses
the distance and gradient in world space, and applies reactions to both
endpoints.

.. code-block:: python

   from hotfish import geom, physics

   field = geom.SignedDistanceField.from_mesh(proxy, voxel_size=.005, padding=.02)
   collider = physics.SDFCollider(field, margin=.005)
   box = model.add_rigid(
       collider, mass_properties=physics.MassProperties.from_mesh(proxy, mass=.25)
   )

Use the same closed, oriented proxy for the SDF bake and the mass
integral, or pass explicit `MassProperties`. For a fixed obstacle use
`add_static()`. For prescribed movement use `add_kinematic()` and update
the pose and world-space velocities with `set_kinematic_pose()`.
The same field grid follows the body's pose.

Stepping, rendering and ML access
---------------------------------

`step(dt, substeps)` advances every environment by `dt` seconds and waits
for completion. `record(frame, dt, substeps)` queues the work in a draw
frame. A scene renderer can bind `world.positions(cloth)` as its position
stream, then draw after recording physics in that frame.

`reset()` restores the compiled state and material coefficients.
`reset([0, 2])` resets only those environments. Use `set_rigid_state()`
to change a dynamic body's pose and world-space velocities, and
`set_elasticity()` to update a deformable's Young's modulus and Poisson's
ratio between steps. A pose view identifies the body-frame origin. A
rigid velocity view contains the linear velocity of the centre of mass
followed by angular velocity, both in world coordinates.

`position_tensor` and `pose_tensor` expose batched GPU storage, in model
declaration order. On a compatible CUDA device use `cuda_shared=True`
when compiling and follow the Tensor external-access rules for PyTorch
and DLPack. Render and step with the graphics device that compiled the
world. A compute-only device is sufficient for headless simulation.

The initial solver performs serial block sweeps within each GPU
environment and runs independent environments in parallel. It solves
discrete rigid–rigid and rigid–deformable contacts and point attachments.
Rigid contact uses analytic fields for primitives and sampled fields
for complex shapes. Use smaller substeps for fast or thin bodies.
This backend targets small coupled scenes and batched experiments.

The headless sample `samples/physics_coupling.py` runs a dynamic box and
elastic patch with either an analytic box (`--validation`) or a voxel SDF
(`--sdf --validation`).

Differentiate elastic energy
----------------------------

`Model.elastic_energy(body, positions, young_modulus, poisson_ratio)` builds
a scalar expression from a deformable body's rest mesh and the supplied
world-space positions. The energy includes shell membrane strain or
tetrahedral solid strain, with shell thickness or solid volume applied to
each element. It is the elastic strain term of the solver. Use it to obtain
energy gradients with respect to positions and the two elastic material
parameters. The stateful `World.step()` and `record()` calls provide forward
simulation.

.. code-block:: python

   from hotfish import tensor

   xyz = tensor.input("positions", (patch.num_vertices, 3))
   young = tensor.parameter("young_modulus")
   poisson = tensor.parameter("poisson_ratio")
   energy = model.elastic_energy(cloth, xyz, young, poisson)
   forces = 0.0 - tensor.grad(energy, xyz)
   energy_and_forces = tensor.compile(device, [xyz, young, poisson], [energy, forces])

The same energy expression works with the PyTorch and TensorFlow adapters
described in :doc:`tensor`. `elastic_energy_density()` evaluates the local
strain term in joules per cubic metre from packed Green strain. Use
`(xx, yy, xy)` for plane stress or `(xx, yy, zz, xy, xz, yz)` for a solid.

Differentiable planar mechanisms
--------------------------------

`PlanarModel` describes point masses joined by axial springs and angular
hinges. `add_motor()` applies equal and opposite torques across a hinge
and returns the actuator row. Its command is normalized, with limits
at -1 and 1 and a configurable maximum torque in N·m. `PlanarGround`
adds normal forces and regularized sliding friction at zero height.
Lengths are in metres and the two coordinates are horizontal position
and height.

`PlanarModel.step()` builds tensor expressions for a semi-implicit step.
Positions and velocities have shape `(particles, batch, 2)`, and the
commands have shape `(actuators, batch)`. Pass `None` for a model with
no motors. The expressions expose gradients through one step to its
input state and commands. A feedback policy can call the compiled step
repeatedly and choose the next command from its current observation.

.. code-block:: python

   from hotfish import direct, physics, tensor

   device = direct.Device()
   model = physics.PlanarModel(ground=physics.PlanarGround())
   a = model.add_particle((-.2, .7), mass=1)
   pivot = model.add_particle((0, .5), mass=1)
   b = model.add_particle((.2, .2), mass=.5, radius=.06)
   model.add_link(a, pivot, stiffness=4000, damping=25)
   model.add_link(pivot, b, stiffness=4000, damping=25)
   model.add_motor(model.add_hinge(a, pivot, b, damping=1), max_torque=10)
   x = tensor.input("positions", (3, 2, 2))
   v = tensor.input("velocities", (3, 2, 2))
   u = tensor.input("commands", (1, 2))
   step = tensor.as_torch(device, [x, v, u], model.step(x, v, u, dt=1 / 300))

The `samples/differentiable_walker.py` sample uses a PyTorch controller to
drive hip and knee motors, and a second network to score the resulting
motion. It checks alternating support over 1.2 seconds. For training it
turns recorded feedback observations into commands for a checkpointed
rollout, compares the controller gradient with a finite difference over
one gait cycle, and checks that an SGD update reduces the loss. Use
`--headless` to run just the checks or `--cuda` to keep the controller and
rollout tensors on a compatible NVIDIA GPU. See :doc:`tensor` for the
rollout API. Contact transitions can make finite-difference comparisons
sensitive to the perturbation size.
This planar solver uses penalty contact and compliant links. The AVBD
`World` continues to provide forward rigid and deformable simulation.

Articulated rigid bodies
------------------------

`Model.add_joint()` connects a parent and child body at a world-space rest
anchor. Pass `None` as the parent to anchor the joint to the world. The
rest axis defines the free rotation of a hinge or the free translation of a
slider. A fixed joint constrains both. The rest configuration has joint
coordinate zero. Optional limits are radians for a hinge and metres for
a slider. `JointSettings` sets the linear and angular stiffness and damping.
Connected bodies skip mutual collision by default.

.. code-block:: python

   hinge = model.add_joint(physics.JointType.HINGE, chassis, wheel,
                           anchor=(.22, 0, .196), axis=(0, 1, 0))
   motor = model.add_motor(hinge, max_effort=.65)
   world = model.compile(device, batch_size=2)
   world.set_motor_commands([.65], instance=0)
   world.step(1 / 120, substeps=4)
   angle_and_rate = world.joint_state(hinge, instance=0)

Motor rows are assigned in declaration order. Commands are clamped to
`[-1, 1]` and scaled to torque in N·m for hinges or force in N for sliders.
The state view reports the coordinate and rate after each step or reset.
The same world can include rigid obstacles, shells and tetrahedral solids.
Use small substeps for stiff joints or light links.

Differentiable contact and friction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Model.rigid_step()` builds a differentiable semi-implicit step from the
same rigid bodies, joints and actuators. Provide `(bodies, batch, 3)`
origins, centre-of-mass linear velocities and world angular velocities,
plus `(bodies, batch, 4)` unit XYZW orientations. The returned expressions
are origins, orientations, linear velocities and angular velocities, in
that order. Motor commands are `(motors, batch)` or `None` for a passive
model. `joint_coordinates()` returns a `(joints, batch)` observation.

The functional step computes contact forces from signed gaps using a
smoothed penalty and a regularized Coulomb friction law. A scalar or
per-environment `friction_scale` expression lets the gradient reach the
friction coefficient. Sphere contacts against spheres, boxes and planes use
analytic distances. Boxes and signed-distance fields also use fixed surface
probes. SDF contact differentiates the trilinear interpolant and its normal
inside each voxel. Grazing probes, feature changes and hinge angle wrapping
can affect finite-difference comparisons. This rigid rollout is suited to
small systems with short substeps. Prescribe stationary and kinematic poses
as inputs. Shell and solid contact uses the forward AVBD world.

.. code-block:: python

   x = tensor.input("origins", (body_count, batch_size, 3))
   q = tensor.input("orientations", (body_count, batch_size, 4))
   v = tensor.input("linear_velocity", (body_count, batch_size, 3))
   w = tensor.input("angular_velocity", (body_count, batch_size, 3))
   u = tensor.input("commands", (model.action_count, batch_size))
   friction = tensor.input("friction_scale", ())
   state = (x, q, v, w)
   following = model.rigid_step(*state, u, dt=1 / 400, friction_scale=friction)
   angles = model.joint_coordinates(*following[:2])
   rollout = tensor.compile_rollout(device, state, u, following,
                                    observations=(angles,), parameters=(friction,)).as_torch()

The `samples/articulated_wheel.py` test drives a hinged wheel on a cart
and checks gradients of chassis travel with respect to both motor command
and friction. `--sdf` uses a finite grid floor. `--cuda` keeps the rollout
on a compatible NVIDIA GPU.

.. automodule:: hotfish.physics
