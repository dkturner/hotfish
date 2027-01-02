.. Copyright (c) 2026 David Turner
   SPDX-License-Identifier: Apache-2.0

Physics
=======

Choosing a solver
-----------------

* For interactive simulation, compile a model into a stateful `World`.
  The AVBD solver supports stiff constraints, contact history, swept rigid and
  deformable contacts and batched feedback. Use `ParticleCoupling(..., solver=physics.AVBD())`
  to step that world alongside a fluid, as in `samples/sph_bowl.py --duck`.
* For gradients through time, pass state explicitly to `model.step_state`
  or `physics.particle_step`. These tensor functions use a semi-implicit
  update and discrete rigid contact. Tune the timestep for the stiffness
  of the force law. Contact derivatives apply within a fixed active set.
  Recording an AVBD step in a graph does not make that step differentiable.
* For cloth or rods, compose sweeps and surface queries in a
  `tensor.StreamGraph`. Differentiate a fixed number of iterations with
  `compile_vjp`, or use `fixed_point` for a converged solve. Compare both
  modes with `samples/inverse_rods.py` and its `--implicit` option.

Building a world
----------------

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
in metres, defaulting to `0.001`, and for triangle meshes uses plane-stress membrane
elements and dihedral bending hinges. `add_solid(vertices, tetrahedra, material)`
uses tetrahedral elastic elements and extracts their boundary faces for contact.
`pin_vertices()` fixes selected vertices at their initial
world positions. `attach_vertex(soft, index, rigid, local_point)` makes
a two-way point attachment. Contact friction is the geometric mean of
the materials' coefficients.

Use ``world.set_vertex_velocities(body, velocities, instance=0)`` to set
one world-space velocity in m/s per deformable vertex, in mesh order.
Pinned vertices stay fixed. Calling ``world.reset()`` clears the velocities.

Spline fabric and weighted pins
-------------------------------

Run ``python spline_cloth.py`` from the `spline cloth ZIP`_ for a pleated
curtain. Add ``--skirt`` to join two curved panels and move their waistband.
Space pauses, R restarts and dragging orbits the camera. Both modes support
``--check --frames 30`` without a window. These examples require a build
that includes ``geom.BSplineSurface``.

.. _spline cloth ZIP: ../tutorial/hotfish-spline-cloth.zip

The knot spans determine the simulation degrees of freedom. Collision and
render resolutions count intervals independently. This example uses 11 × 13
controls, 16 × 20 contact intervals and 81 × 101 render vertices.

.. code-block:: python

   from hotfish import direct, geom, physics

   device = direct.Device()
   panel = geom.BSplineSurface.rectangle(1.2, 1.5, spans=(8, 10), degree=3)
   fabric = physics.FabricMaterial(area_density=.24, warp_stiffness=800,
       weft_stiffness=500, shear_stiffness=90, bending_stiffness=.001)
   model = physics.Model()
   model.add_static(physics.Plane(), position=(0, 0, -1))
   cloth = model.add_shell(panel, fabric, collision_resolution=(16, 20))

   def weight(u, v):
       t = min(1., max(0., (v - .6) / .3))
       return t*t*(3 - 2*t)

   pins = model.pin_surface(cloth, weight=weight, stiffness=1600, damping=.02)
   world = model.compile(device)
   grid = world.sample_surface(cloth, resolution=(80, 100))
   world.step(1/60, substeps=4)
   grid.update()

The rectangle starts in the XY plane at the origin. ``pose`` places it in
the world. For curved rest geometry, supply ``control_points``, clamped
``knots_u``, ``knots_v`` and degree 2 or 3 per axis. Parameters are normalized
to [0, 1]. ``panel.shape`` returns ``(nu, nv)``. Flat control index ``j*nu+i``
has column i along u and row j along v. Use ``evaluate(u, v)``,
``normal(u, v)`` and ``derivatives(u, v)`` to query rest geometry.
``insert_knot_u(u)``, ``insert_knot_v(v)`` and ``refine(2, 2)`` preserve shape.
Refine before adding the panel. Shells require C¹ interior continuity.

Choosing the restraint
~~~~~~~~~~~~~~~~~~~~~~

* Weight 0 releases a point. Weight 1 holds it exactly. For intermediate
  weights the spring stiffness is ``stiffness * w / (1 - w)``. A value of
  .5 uses the specified stiffness. The resulting displacement also depends
  on load, damping and the neighboring controls.
* ``pin_surface`` anchors controls to their world-space rest positions.
  Pass a scalar or callable as ``weight``, an array of shape ``(nv, nu)``
  or ``(nu*nv,)`` as ``weights``, or a grayscale file as ``weight_map``.
  Functions and images are sampled at Greville abscissae, the averages of
  the interior knots of each basis function. White fixes a control and black
  releases it. Image top corresponds to v = 1. The stiffness is per unit
  area and scales with the integrated rest area of each control.
* For animation, use ``attach_surface(cloth, target=controls, weight=weight)``.
  Update either handle with ``world.set_constraint_targets(pins, xyz)``
  or ``world.set_constraint_weights(pins, weights)``. All batch instances
  share these values. Use a flat sequence of rows or a packed float32
  tensor view of shape ``(N, 3)`` or ``(N,)`` respectively. Updates persist
  across world resets. The GPU path clamps weights to [0, 1].
* ``pin_point(cloth, (.3, .8), weight=.7)`` evaluates the surface at that
  parameter pair. ``pin_edge(cloth, "v_max")`` constrains the boundary
  controls. ``attach_point(cloth, uv, rigid, local_point)`` couples a surface
  point to a rigid body in its local frame. Point stiffness is in N/m.
  Mesh shells and solids also accept ``pin_vertices(body, indices, weights=values)``.
  Omitting weights and settings retains the original fixed vertices.

Join panels with ``model.add_seam(a, "u_max", b, "u_min", kind="stitched")``.
Edges can also be ``v_min`` or ``v_max``. Match partial intervals with
``range_a`` and ``range_b``, and set ``reverse=True`` for opposite directions.
``elastic`` gives the stitches compliance. ``smooth`` and ``creased`` add
bending resistance with a rest angle of zero or ``angle`` radians. The
angle is measured about the increasing tangent of the first edge.
Seams and interior pins use iterative projections. Increase the number of
solver iterations if several constraints share controls.

Simulation and rendering
~~~~~~~~~~~~~~~~~~~~~~~~

``world.positions(cloth)`` contains only the XYZ controls. Contact uses
a sampled triangle mesh, with corrections transferred back through the
mass-weighted transpose of interpolation. The default collision resolution
is twice the control count minus twice the degree per axis.
Choose enough samples to resolve the smallest collider.

Build a scene mesh from ``grid.rest_positions``, ``grid.triangles``,
``grid.rest_normals`` and ``grid.texcoords``. Bind ``grid.positions.view``
and ``grid.normals.view`` as vertex buffers. ``grid.tangents`` follows u.
In a draw loop record ``world.record(frame, dt, substeps=4)`` followed by
``grid.record(frame)`` before drawing. For arbitrary samples, use
``B = panel.basis(uv_pairs)``, then ``B.apply(controls)`` or
``B.transpose_apply(forces)``. The derivative operators ``B.du``, ``B.dv``,
``B.duu``, ``B.duv`` and ``B.dvv`` have the same interface. NumPy arrays
and tensor expressions work directly. Supply ``device=device`` for GPU tensors.

Material laws and differentiation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Membrane moduli are in N/m, bending rigidity in N m, density in kg/m²
and damping in seconds. ``grain_angle`` rotates the warp from the u tangent
in radians. An isotropic ``ElasticMaterial`` uses plane stress and converts
volume density to area density with the shell thickness.

The solver integrates each nonempty span using 4 × 4 Gauss quadrature.
Warp and weft have independent tensile and compressive moduli. For each
direction the sign of its Green strain selects the modulus. Stress is
continuous at zero, where the tangent uses the tensile modulus. If
``coupling`` is nonzero its square must be no larger than the product of
the smaller warp modulus and the smaller weft modulus.

.. code-block:: python

   woven = physics.FabricMaterial(
       area_density=.32, warp_stiffness=600, weft_stiffness=850, shear_stiffness=2,
       warp_compression_stiffness=.6, weft_compression_stiffness=.85,
       warp_bending_stiffness=.000035, weft_bending_stiffness=.000060,
       twist_stiffness=.000040, damping=.005, bending_damping=.003)

Omitting a compression modulus uses the tensile modulus. Omitted warp,
weft and twist rigidities each inherit ``bending_stiffness``. Bending energy
per unit area is half the weighted sum of squared curvature changes
along warp and weft, plus ``twist_stiffness * kuv**2``.

``damping`` and ``bending_damping`` are independent relaxation times for
the membrane and curvature. Bending damping defaults to zero. Both use
the change of the corresponding strain between consecutive configurations.
Pure translation and rotation preserve the surface metric and curvature
and therefore produce no viscous stress. ``fabric_energy`` reports stored
energy alone.

A custom law supplies scalar energy **per unit rest area**. Use
``s.energy(m)`` to include the built-in directional coefficients.
This example adds strain stiffening along the warp.

.. code-block:: python

   def density(s, m):
       warp2 = s.warp * s.warp
       return s.energy(m) + 2*m.warp*warp2*warp2

   model.set_fabric_energy(cloth, density)
   world = model.compile(device, physics.AVBD(fabric_linear_iterations=4))

The callback runs once to build the graph. Use pointwise float32 tensor
operations on its arguments and numerical constants. The solver supplies
the area and damping terms. For a nonlinear law, each damping term uses
the stress increment from changing that strain group while holding the
other group at its previous value.

The default ``FabricTangent.GAUSS_NEWTON`` linearises strain and curvature
at each nonlinear iteration. ``FabricTangent.EXACT`` includes geometric
stiffness. The solver applies the full tangent to search directions
without assembling a dense matrix. It uses the 3 × 3 diagonal blocks
as a preconditioner for conjugate gradients (PCG). A shift regularises
indefinite preconditioner blocks. Non-positive curvature truncates PCG,
using the preconditioned residual if encountered on the first direction.

``AVBD.iterations`` controls the nonlinear sweeps. Each uses up to
``fabric_linear_iterations`` PCG steps (default four). Increasing the
inner count can help with stiff or finely subdivided panels. It also
increases the cost of every sweep.

``world.set_fabric_material(cloth, material)`` updates the moduli and
damping for every instance, including after a reset. Supply one
``FabricMaterial`` or a list of ``model.fabric_point_count(cloth)`` entries
in quadrature order (u varies fastest). Keep density and grain angle
unchanged because they determine mass and the reference basis.
This updates the compiled world. ``model.fabric_energy(cloth, x)`` evaluates
the declared law with the model's original coefficients and a float32
``(controls, 3)`` position expression. ``model.fabric_strain(cloth, x)``
exposes the quadrature data. Run ``python inverse_fabric.py`` with NumPy
to recover warp stiffness from a strip tensile test.

For a custom solve use ``model.fabric_solve(x, previous, dt, external)``.
It returns a **displacement** for all the spline panels. Keep
``previous`` fixed throughout a substep. Supply inertia and any pin
or contact terms in ``external`` as a ``VertexBlock`` in physical units,
including the time step squared on force and stiffness terms. The
optional ``mapping`` lists a shared row for every control in panel order.
Sum both panels' contributions to mass at a stitched control.

For a warm start, pass an ``initial`` float32 displacement with the same
shape as ``x``. The solver applies the tangent to this estimate once to
form the initial residual. Discard an old estimate after large contact
or pose changes.

Set ``relative_tolerance`` to a fraction such as ``1e-3`` to stop updating
the displacement when the preconditioned residual norm falls to that
fraction of its starting value. The GPU skips the remaining element
tangent evaluations. The compiled graph still dispatches the remaining
stages up to ``linear_iterations``. The defaults use a zero displacement
estimate and a fixed iteration budget. Gradients follow the selected
iteration path.

.. code-block:: python

   # One panel. Each position or target expression has shape (controls, 3).
   import numpy as np
   from hotfish import tensor

   mass = tensor.constant(np.asarray(model.fabric_masses(cloth), np.float32))[:, None, None]
   inertia = physics.inertia_block(x, target)
   external = physics.VertexBlock.unpack(inertia.packed()*mass)
   dx = model.fabric_solve(x, previous, dt, external, linear_iterations=4)

For a panel-local diagnostic, ``model.fabric_blocks(cloth, x, previous, dt)``
gives the negative gradient and the diagonal blocks alone.
``model.fabric_tangent_product(cloth, x, previous, direction, dt)``
includes the off-diagonal contributions. Both include damping and the
factor ``dt**2``. Inputs are float32 arrays of shape ``(controls, 3)``.
The corresponding C++ methods are ``Model::fabricSolve``,
``Model::fabricMasses``, ``Model::fabricBlocks`` and
``Model::fabricTangentProduct``.

Differentiable trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a model containing only spline panels, ``fabric_step`` builds a
functional substep from the same material, PCG and constraint
equations. It supports weighted pins, point constraints and seams.
Positions and velocities have shape ``(controls, batch, 3)``. Choose the
same timestep per substep and iteration count as the world for comparisons.
``step_state(state, None, dt)`` uses one sweep and the declared coefficients.

.. code-block:: python

   from hotfish import tensor

   state = model.state_inputs()
   acceleration = tensor.input("a", state.deformable_position.shape)
   coefficients = tensor.input("coefficients", (6,))
   next_state = model.fabric_step(state, .01, iterations=1,
                                  material=coefficients, acceleration=acceleration)
   rollout = tensor.compile_rollout(device, state, acceleration, next_state,
                                    parameters=[coefficients], checkpoint_interval=4)

Pass ``linear_iterations`` to match the world's inner iteration count.
Material fields can be uniform ``(C,)``, spatial ``(points, C)`` or batched
``(points, batch, C)``. Points are concatenated in panel declaration order.
The original six columns are warp, weft, shear, bending, damping and
coupling. Six-column fields imply symmetric compression, isotropic bending
and zero bending damping. Use ``woven.coefficients()`` for all twelve columns.
The additional columns are bending damping, warp bending, weft bending,
twist, warp compression and weft compression, in that order.

Optional ``weights`` and ``targets`` use shapes ``(rows,)`` and ``(rows, 3)``
in constraint declaration order, shared across instances. Gradients for
pin strength apply between the released and fixed endpoints.

Use ``World`` for automatic collision detection and two-way rigid coupling.
The functional graph accepts externally computed ``position_correction``
and ``velocity_impulse`` fields in control coordinates, in metres and m/s,
respectively. They have the same shape as positions. The graph does not
differentiate the stateful collision search or recorded world commands.
For large panels, compile once and reuse the step or rollout. Each extra
sweep expands the functional graph.


Soft solids
-----------

Extract the `jelly cube ZIP`_ and run ``python jelly_cube.py`` with Hotfish
1.4.1 or later. The sample tosses a tilted 10 cm cube across an open
glass box measuring 28 × 25 × 18 cm inside. The cube spins as it
travels at about 1.5 m/s toward the glass. Adjust ``VELOCITY`` and ``SPIN``
in the sample to change the toss. The jelly has a Young's modulus of
6500 Pa and a damping time of 0.001 s.

The window runs at quarter speed. Drag to orbit, press Space to pause
or R to repeat the toss. Try ``--young 3500`` for a softer cube. Increasing
``--cells`` refines the tetrahedral simulation mesh while the smooth render
surface stays the same.

Run ``python jelly_cube.py --check --frames 30`` to verify that the default
toss reaches the wall and floor and compresses without inverting any
tetrahedra. For experiments with other settings, use ``--headless`` to
report deformation and penetration without requiring both impacts. Each
headless frame advances 16 substeps at 960 Hz.

.. _jelly cube ZIP: ../tutorial/hotfish-jelly-cube.zip

The following example drops a softer cube straight onto a plane.

.. code-block:: python

   from hotfish import direct, physics

   device = direct.Device()
   model = physics.Model()
   model.add_static(physics.Plane())
   mesh = physics.TetrahedralMesh.box((.1, .1, .1), cells=(2, 2, 2),
                                      origin=(-.05, -.05, .05))
   material = physics.ElasticMaterial(law=physics.ElasticLaw.STABLE_NEO_HOOKEAN,
                                      young_modulus=2000, poisson_ratio=.42, damping=.002)
   jelly = mesh.add_to(model, material=material)
   world = model.compile(device, physics.AVBD(continuous=True))
   world.step(1/60, substeps=8)

The default law is ``ElasticLaw.STVK``. The stable Neo-Hookean law for
solids uses the signed volume ratio J and the deformation gradient F.
Its energy per rest volume is
``mu/2 * (sum(F**2) - 3) - mu * (J - 1) + (lambda + mu)/2 * (J - 1)**2``.
Young's modulus and Poisson's ratio set the small-strain Lamé coefficients.
Larger Poisson's ratios resist volume change. Values close to 0.5 require
more iterations and can make linear tetrahedra artificially stiff.
The optional solid damping time in seconds scales a Kelvin–Voigt
response to changes in Green strain. Zero disables damping.

For both laws AVBD checks the predicted deformation over the substep,
restarting affected solids from the previous positions when the volume
bound fails. During each vertex update the signed determinant is affine
in that vertex. AVBD limits the displacement to keep J above 0.02.
This assumes a valid starting mesh. The limiter prevents a change of
orientation but cannot restore the shape of a collapsed St. Venant–Kirchhoff
element. Use stable Neo-Hookean elasticity for large strains. ``mesh.volume_ratios(points)`` yields
the signed ratios for a CPU snapshot. The functional ``coupled_step``
supports both laws and strain-rate damping. It uses discrete rigid
contacts and has no AVBD inversion limiter or deformable pair constraints.

Rest meshes and rendering
~~~~~~~~~~~~~~~~~~~~~~~~~

``TetrahedralMesh(vertices, tetrahedra)`` accepts imported arrays.
It normalizes winding, checks shared faces and rejects degenerate or
poorly shaped elements. ``min_quality`` defaults to 0.0001. The mean
ratio is one for a regular tetrahedron and approaches zero for slivers.
``mesh.improve_quality()`` returns a new mesh with the same boundary.
It moves interior points only when the worst incident quality improves.
These local checks cannot detect all overlaps between unrelated cells.

``TetrahedralMesh.from_mesh(surface, cell_size)`` builds a grid proxy
for a closed triangle surface. The grid includes interior and boundary
cells, each subdivided into six tetrahedra. Its stair-stepped boundary
can add mass, fill narrow gaps and round out small cavities. Decrease
``cell_size`` to resolve finer features. Supply a conforming tetrahedral
mesh directly when the exact boundary matters.

.. code-block:: python

   # surface and mesh share a local rest frame. Bind once before drawing.
   xyz, normals, update = mesh.bind_surface(device, world.positions(jelly), surface)
   builder.bind_vertex_buffer(draw_mesh, "position", xyz.view)
   builder.bind_vertex_buffer(draw_mesh, "normal", normals.view)
   # Inside a draw frame, before drawing the surface
   world.record(frame, 1/60, substeps=8)
   update.record(frame)

Each render vertex must lie inside the volume. The binding searches
the rest tetrahedra once. GPU tensor operations interpolate positions
with four barycentric weights and recompute area-weighted vertex normals.
The sample uses a rounded surface with a separate resolution.

Deformable contact
~~~~~~~~~~~~~~~~~~

Set ``AVBD(soft_contact_distance=.001, self_contact=True, continuous=True)``
for a one-millimetre separation between deformable surfaces, plus half
the thickness of each shell. Zero distance disables pair queries by
default. Self-contact requires a positive distance. Nonincident
vertex–triangle and edge–edge features participate. Start with separated
surfaces and choose a distance smaller than local mesh features.
The contact report identifies both bodies, which can be the same handle.

With ``continuous=True``, AVBD sweeps vertices against rigid shapes
and advances deformable feature pairs along the predicted linear motion.
It uses the swept witnesses in the substep solve and removes remaining
closing velocity by impulses. Finite iteration counts, grazing paths
and contact created during a solver correction can still cause penetration.
Use smaller substeps for fast or highly compressed objects. For many
faces the theoretical maximum contact count is quadratic. Prefer the
default capacity with blocking retry over reserving the maximum.

For a single world with many vertices, try ``AVBD(multi_workgroup=True)``
or the sample's ``--multi-workgroup`` option. Each color of the rest mesh
runs as a separate dispatch. Vertices coupled by active deformable
pair constraints run serially after the colors to avoid concurrent
writes. Contact generation and rigid updates also remain serial in this
mode. The order differs from the default solver. Measure the effect
on your workload because dispatch overhead can dominate small meshes.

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

Rigid contact sampling
~~~~~~~~~~~~~~~~~~~~~~

Both the forward world and the differentiable solver sample the SDF's
zero surface in local coordinates. By default, every grid edge with one
negative and one nonnegative endpoint contributes a point. This covers
recesses, inner walls and separate components. The collider builds the
points on first use and shares them across its instances.

.. code-block:: python

   # Refine contact sampling without baking another distance grid.
   collider = physics.SDFCollider(field, margin=.002,
                                  sample_spacing=field.voxel_size / 2)
   print(collider.sample_count)
   points = collider.surface_samples()  # Local XYZ positions for inspection

`sample_spacing` is a positive length in the grid's units. For a smaller
spacing, each voxel face is subdivided into an integer number of equal
intervals along each axis. Intersections use the same trilinear field as
the solver. Halving the spacing typically quadruples the number of probes.
A collider can store up to 33,554,432 probes.

For a spacing larger than a voxel, nearby crossings are grouped into
spatial bins, keeping the two crossing directions on each axis separate.
Each bin retains a point on the surface. Coarsening can miss small features.

A rigid pair tests both surfaces where available. The forward solver
retains at most eight contact points per pair, favouring deeper contacts
among nearby candidates. The tensor solver keeps fixed probe locations
and averages their forces and moments per pair using estimated surface
area and squared penetration depth. This keeps a broad flat contact's
stiffness independent of the probe count. Particle queries and deformable
surface probes sample the field directly and do not use this setting.

Choose a voxel size that resolves the geometry and a probe spacing small
enough to hit the narrowest expected contact patch. Finer sampling cannot
recover features missing from the grid. The default contacts are discrete.
Use substeps to keep movement, including rotation at the surface, small
relative to the thinnest wall.

The forward world builds one body-local bounding volume hierarchy over
each collider's probes. It skips entire subtrees outside the other
collider's bounds. For a grid target it also bounds the change in the
interpolated distance using the maximum grid slopes. This can reject
probes inside a hollow object, far from its walls. The functional solver
keeps the full fixed set for differentiation.

Swept rigid contacts and warm starting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   solver = physics.AVBD(continuous=True, warm_start=True)
   world = model.compile(device, solver=solver)

Both options default to false. With `continuous=True`, the broad phase
includes motion during each substep. The narrow phase sweeps a sphere's
centre with its radius, or each box or SDF probe, against the other
collider. It advances along the segment in the target's local frame and
keeps the first impact manifold. The block solver enforces these contacts
at the predicted pose. It then removes residual closing velocity with
normal and friction impulses, including the angular response. These
impulses contribute to `contact_force_tensor`. The response is inelastic
and does not split the substep at impact. With `contact_report=True`,
`hit.impact_fraction` gives the first crossing on the predicted segment
from 0 to 1 for swept contacts in the last substep. Other contacts
report `None`.

The sweep follows the predicted angular displacement, including full turns,
for both rigid probes and moving deformable vertices. It splits the path
in the target frame into up to 256 chords per substep. The subdivision
targets a maximum chord error of 0.1 mm. The error bound grows when the
cap is reached. Each chord uses up to 96 conservative advances. The solver
also tests the final pose when no crossing is found. Use positive SDF padding larger than the incoming sphere radius
plus the pair margin. Narrow features between probes, grazing contacts
and fast rotation can still require smaller substeps. Functional steps use discrete tests. See
`Deformable contact`_ for swept surface queries.

With `warm_start=True`, the solver matches rigid witnesses by body pair,
local anchors and normal alignment. A match seeds the new contact with
a damped, bounded estimate of the previous normal and friction forces.
The cache holds up to eight records per body pooled across each environment.
Unmatched contacts start cold. Reset and explicit pose edits invalidate
the affected environment's history. Rollback restores the cache with the
rest of the state.

Kinematic targets
~~~~~~~~~~~~~~~~~

Animation and controller programs can supply kinematic poses and velocities
in GPU order.
Use packed float32 pose and velocity views. For `K = len(world.kinematic_bodies)`,
their shapes are `(batch, K, 7)` and `(batch, K, 2, 3)`. Body rows follow
`world.kinematic_bodies` in declaration order. Each pose is XYZ followed
by an XYZW quaternion. Each velocity row contains world-space linear
and angular velocity. The solver normalizes each quaternion and skips an
entire row if a component is nonfinite or its quaternion has invalid length.

.. code-block:: python

   targets = physics.KinematicTargets(poses.view, velocities.view)
   animation.record(frame, inputs, [poses.view, velocities.view])
   world.record(frame, dt, kinematic_targets=targets)

`step` and `submit` accept the same keyword alongside motor commands.
The solver applies targets before the first substep. Their poses and velocities
remain prescribed until the next update or reset. Contact overflow restores the
state from before the targets were applied.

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

The world selects the work for each environment on the GPU at every
substep. It first predicts motion under gravity, joints and motors, then
detects contacts at the predicted poses. A rigid body in free flight
accepts that prediction. A body in contact or attached to a deformable
receives an AVBD correction. Movable deformable vertices with incident
elastic elements continue to solve for strain in free flight.

For a rigid correction, the solver computes the translation first. If
that also balances the angular equation, it can use the translation
directly. Otherwise it solves for coupled translation and rotation.
Sweeps stop when one whole sweep leaves every updated pose, vertex,
constraint multiplier and penalty unchanged. `AVBD(iterations=8)` sets
the maximum number of sweeps per substep.

After a step, each row of `world.solver_stats_tensor` gives the number of
substeps completed by prediction alone followed by the total number of
block sweeps. Both counts use `uint32`. A ball that hits the floor on
the second of four substeps can report one prediction-only substep and
sweeps for the three in contact. Reset clears the selected rows. A
rolled-back step reports zero completed work for the entire batch.

Independent environments run in parallel. A small, rigid-only single
world can also distribute independent body updates within a workgroup.
Both schedules preserve the dependencies of the block sweep.
Rigid contact uses analytic fields for primitives and sampled fields
for complex shapes. Use smaller substeps for fast or thin bodies.
Each rigid body and deformable vertex visits its own contacts in the solve.
For larger scenes, the GPU refits bounding-volume hierarchies to predicted
body poses and deformed surface triangles each substep. Bounds include
the collision margins. Infinite planes use a separate half-space query.
Small scenes use a direct pair scan. `AVBD(broad_phase=False)` selects the
direct scan for comparison, disabling both pair and probe culling.

Contact storage and overflow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`AVBD(contact_capacity=0)` sizes compact contact storage from the model.
Use a positive value to request an initial number of contact slots per
environment. `World.contact_capacity` reports the allocated slot count.
If a dense scene exceeds the allocation, the GPU restores the entire
batch to its state before that step, including poses, velocities and
observations. A blocking `step()` grows storage and retries the step.

To guarantee capacity up front, call `world.reserve_max_contacts()` once
before submitting or recording steps. It reserves the compiled model's
worst-case contact count for each environment and preserves the current
simulation state. Subsequent steps can skip the contact-overflow checkpoint.
The call raises an exception if the required buffers exceed device limits or
available memory.

For `submit()`, wait for the submission before inspecting the result.
After `record()`, submit the enclosing frame and wait for its completion.

.. code-block:: python

   world.submit(dt, substeps=4, commands=commands).wait()
   status = world.collision_status()
   if status.rolled_back:
       print("Contact capacity exceeded in", status.overflowing_instances)
       world.retry_overflow(dt, substeps=4, commands=commands)

`retry_overflow` blocks, grows storage as needed and returns true after
replaying the failed step. It returns false without advancing if there
is no rollback. Reuse the same timestep, substep count and inputs,
including any kinematic targets and loads. Keep the input buffers
unchanged until recovery completes. Only the failed physics step is
replayed. Resubmit any later steps or dependent rendering separately.

For GPU access, read `world.collision_stats_tensor`. Its packed uint32 rows in environment order are
`(peak_candidate_pairs, peak_stored_contacts, overflow, rolled_back)`.
The first two columns are the largest per-substep counts during the step.
`overflow` identifies environments that exhausted storage, and
`rolled_back` is set for every environment if the batch was restored.
The failure stays visible and pauses subsequent steps until storage grows
or the whole world is reset. Use `world.reserve_contacts(capacity)` to
grow storage before resubmitting the failed step. Reserve outside the
current graphics frame.

The headless sample `samples/physics_coupling.py` runs a dynamic box and
elastic patch with either an analytic box (`--validation`) or a voxel SDF
(`--sdf --validation`).

Batched motor feedback
----------------------

Pass a packed float32 `commands` tensor view of shape `(batch, motors)` to
`step()`, `submit()` or `record()`. The command rows follow environment
order and motor declaration order. The solver reads the commands on the
GPU, clamps them to `[-1, 1]`, and treats nonfinite entries as zero.
Tensor commands apply to that step and its substeps. `set_motor_commands()`
sets the persistent host commands used by steps with no tensor argument.

Use `submit()` to enqueue work on a compute device and keep the returned
completion handle when a host wait is needed. `record()` lets a tensor
program write the command buffer and the world consume it in the same
graphics frame. The next program can read the resulting observations
directly in that frame.

`joint_tensor` has shape `(batch, joints, 2)` and stores each coordinate
and rate. `contact_force_tensor` has shape `(batch, rigid_bodies, 3)` and
reports net collision force in world-space newtons, averaged across the
most recent step's substeps. This includes reactions on static and
kinematic bodies, as well as forces from rigid–deformable contacts.
The forces exclude gravity, motors, joints and point attachments. Reset
clears contact forces in the selected environments. An empty joint or
rigid-body axis is represented by one zero row.

For a PyTorch feedback loop on a compatible CUDA GPU, compile the world
and allocate the commands with `cuda_shared=True`. Use one CUDA stream for
observation reads, policy inference and command writes.

.. code-block:: python

   world = model.compile(device, batch_size=batch_size, cuda_shared=True)
   commands = tensor.Tensor(device, (batch_size, model.action_count), cuda_shared=True)
   stream = torch.cuda.Stream(device=device.cuda_sharing.device_index)
   with torch.cuda.stream(stream), torch.no_grad():
       for _ in range(60):
           with world.joint_tensor.external_access(stream=stream.cuda_stream) as shared:
               joints = torch.from_dlpack(shared).clone()
           with world.contact_force_tensor.external_access(stream=stream.cuda_stream) as shared:
               forces = torch.from_dlpack(shared).clone()
           with commands.external_access(stream=stream.cuda_stream) as shared:
               torch.from_dlpack(shared).copy_(policy(joints, forces))
           finished = world.submit(1 / 120, substeps=3, commands=commands.view)
   finished.wait()

With TensorFlow, copy observations to a fresh CUDA tensor using
`copy_to_dlpack()` on blocking `external_access()`. Pass the capsule from
`tf.experimental.dlpack.to_dlpack()`. Use `copy_from_dlpack()` on the
command allocation to copy the packed policy output back on the GPU.
The tensors must match shape, dtype and CUDA device. See the
`check_cuda_feedback()` release case for a complete TensorFlow loop.

URDF robots and camera observations
-----------------------------------

`load_urdf()` loads an articulated robot into a `Model`. The returned
`URDFRobot` exposes link and joint handles by name. Its `motors` mapping
gives the column for each motor in a batched command tensor.

Use `import_urdf(model, path)` to add a robot to a model that already has
terrain or other robots. It validates the assembly before adding it.
Each import returns its own name mappings. Instances of the same file can
therefore use the same link names and still have independent handles.

.. code-block:: python

   model = physics.Model()
   model.add_static(physics.Plane())
   left = physics.import_urdf(model, "arm.urdf", base_pose=physics.Pose((-2, 0, 0)))
   right = physics.import_urdf(model, "arm.urdf", base_pose=physics.Pose((2, 0, 0)))

The importer supports fixed, revolute, continuous, and prismatic joints,
with one box, sphere, or cylinder collision per physical link. Cylinder
contacts use a sampled signed-distance field. Moving links supply mass and
inertia. The importer applies joint and collision origins and rotates the
inertia into the collider's local frame. The base is fixed by default.
An empty root linked to the base by one fixed joint can serve as a world
frame. Positive joint effort limits create motors. The current solver
requires bounded hinge limits strictly inside `(-pi, pi)`.

The imported collision geometry is also the geometry used by the camera.
URDF visuals, mesh and compound collisions, mimic joints, joint velocity
limits and dynamics tags, actuator transmissions, and simulation extensions
are outside this importer's supported subset. See the `URDF format guide`_
for the file schema.

`RobotCamera` renders one view of the robot for each instance of a world
compiled from its model. Create the world and camera on the same graphics
device. Use `set_view()` between frames to position each camera in world
coordinates. A camera can capture after `world.record()` in the same frame,
using the new poses directly from GPU storage.

.. code-block:: python

   device = direct.Device(graphics=True)
   robot = physics.load_urdf("samples/robot_camera.urdf")
   world = robot.model.compile(device, batch_size=2)
   camera = physics.RobotCamera(device, robot, world, width=320, height=240,
                                host_visible=True)
   for i in range(world.batch_size):
       camera.set_view(i, (0, -3, 0.6), (0, 0, 0.6))
   with direct.DrawScope(device) as frame:
       world.record(frame, 1 / 120, substeps=2)
       observations = camera.record(frame)
       frame.submit().wait()

The float32 observation tensor has shape `(batch, height, width, 4)` and
starts at the top-left pixel. The four channels are link ID, depth in metres
along the camera's forward axis, zero, and validity. Robot pixels have
validity one. Background pixels are all zero. The read-only `camera.labels`
mapping gives the ID for each link. Capture overwrites the same GPU tensor.
Set `cuda_shared=True` in place of `host_visible=True` for CUDA DLPack
access after submission, as described in :doc:`tensor`.

`PoseCamera` also works with hand-built or replayed scenes. Supply a float32
pose view of shape `(batch, bodies, 7)` containing XYZ origins and unit XYZW
quaternions, followed by body-local triangle meshes. The pose view can come
from a world or an ordinary tensor on the camera's device. Each distinct
label receives an ID in order of appearance. Meshes sharing a label share
an ID. Imported robots expose their collision meshes through `robot.meshes`.

.. code-block:: python

   mesh = geom.PolygonMesh.cuboid(.4, .4, .4).to_triangle_mesh()
   bindings = [physics.BodyMesh(tool_body, mesh, "tool")]
   camera = physics.PoseCamera(device, poses.view, bindings)

A local webcam
~~~~~~~~~~~~~~

`pyscene.Webcam` opens a local camera by device index using OpenCV and
returns an independent float32 RGB tensor of shape `(height, width, 3)`
for each frame, resized to the requested width and height. Values are
normalized to `[0, 1]` and the first row is the top of the image. The webcam
supplies real RGB frames independently of the simulated depth and masks.
See the `OpenCV VideoCapture documentation`_.

.. code-block:: sh

   python -m pip install opencv-python
   python samples/robot_camera.py --webcam 0 --output observations.npz --preview

Omit `--webcam` to run without hardware. The NPZ contains `link_id`,
`depth_m`, `valid`, and `link_names`, plus `webcam_rgb` if requested.
Saving or displaying a capture requires NumPy. Omit `--preview` for
capture without a window, or omit `--output` to preview without saving.

Open a saved capture in a Hotfish window. Both simulated environments appear
with a shared depth scale and a link legend, alongside the webcam frame if
present. Pass `--instance 0` to focus on the first environment.

.. code-block:: sh

   python samples/robot_camera.py --view observations.npz

Steer the simulated arm with your hand
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: sh

   python samples/robot_camera.py --follow

Keep your hand outside the box during calibration. When the prompt changes,
wave your hand left or right inside the box. The mirrored webcam panel
marks the largest detected foreground shape. Its horizontal position sets
the shoulder's target angle, and a motor controller drives the physics
joint toward it. The arm holds its last target when the shape leaves view.
Target angle, measured arm angle, and tracking error are displayed in degrees.

Keep the webcam and background steady. Click **Recalibrate** after moving
the camera or changing the lighting. Use `--webcam 1` to select another
camera. Tracking uses OpenCV's background subtraction and runs locally.

.. _URDF format guide: https://ros-industrial.github.io/ros2_i_training/_source/urdf/introduction.html
.. _OpenCV VideoCapture documentation: https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html

Differentiate elastic energy
----------------------------

`Model.elastic_energy(body, positions, young_modulus, poisson_ratio)` builds
a scalar expression from a deformable body's rest mesh and the supplied
world-space positions. The energy includes shell membrane strain or
the selected solid energy, with shell thickness or solid volume applied to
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
St. Venant–Kirchhoff term in joules per cubic metre from packed Green strain. Use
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

Named state and live world bindings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`model.state_inputs(batch_size)` declares entity-major tensor inputs with named fields.
`model.initial_state(batch_size)` produces constant expressions with the same shapes
and the model's rest state. Use `physics.initial_values(model, batch_size)` to obtain
the same values as NumPy arrays for PyTorch or TensorFlow.
`model.step_state(state, actions, dt)` builds a rigid or
coupled rollout step and returns the corresponding named tuple. These tuples also
work as sequences in `tensor.compile` and `tensor.compile_rollout`.
When combining two states in one graph, pass distinct `name_prefix` strings
to `state_inputs` or `bind_state` so their input declarations have unique names.

To use a live world as the input to a controller or observation program, build
its binding once. For example, to capture linear velocities into a packed tensor:

.. code-block:: python

   live = world.bind_state()
   velocity = live.state.linear_velocity
   output = tensor.Tensor(device, velocity.shape)
   observe = tensor.compile(device, live.inputs, [velocity])
   # Record after world.record(frame, ...) to observe the updated velocities.
   observe.record(frame, live.views, [output.view])

Use the binding views only as program inputs. They read the current world
buffers in GPU order. The expressions unpack poses and velocities into `(entity, batch, components)` fields. Only fields
present in the model appear in the tuple. Rigid origins are in world space and
linear velocities refer to centres of mass. Motor commands for a world are
`(batch, motors)`. A functional controller producing `(motors, batch)` can
use `commands.transpose(0, 1)` as its output expression to supply a world.

Differentiable contact and friction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Model.rigid_step()` builds a differentiable semi-implicit step from the
same rigid bodies, joints and actuators. Provide `(bodies, batch, 3)`
origins, centre-of-mass linear velocities and world angular velocities,
plus `(bodies, batch, 4)` unit XYZW orientations. The returned expressions
are origins, orientations, linear velocities and angular velocities, in
that order. Motor commands are `(motors, batch)` or `None` for a passive
model. `joint_coordinates()` returns a `(joints, batch)` observation.

`rigid_step`, `coupled_step` and `step_state` accept optional `forces` and
`torques` keyword expressions. Each is a float32 `(bodies, batch, 3)`
tensor in world axes. Torques are about the centre of mass. The solver
adds these loads to the joint and contact contributions before integrating
dynamic bodies. Static and kinematic bodies ignore applied loads.

The functional step computes contact forces from signed gaps using a
smoothed penalty and a regularized Coulomb friction law. A scalar or
per-environment `friction_scale` expression lets the gradient reach the
friction coefficient. Sphere contacts against spheres, boxes and planes use
analytic distances. Boxes and signed-distance fields also use fixed surface
probes as described in `Rigid contact sampling`_. SDF contact differentiates
the trilinear interpolant and its normal inside each voxel. Grazing probes,
feature changes and hinge angle wrapping can affect finite-difference
comparisons. This rigid rollout is suited to small systems with short
substeps. Prescribe stationary and kinematic poses as inputs.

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

Differentiable coupling
-----------------------

`Model.coupled_step()` integrates rigid bodies, elastic triangle shells
and tetrahedral solids in one differentiable step. Its state is the four
rigid expressions accepted by `rigid_step()` followed by deformable
positions and velocities, each with float32 shape `(vertices, batch, 3)`.
The vertex axis concatenates the deformable bodies in declaration order.
`deformable_rest_positions` supplies world-space rest positions in this
same order. The result returns six next-state expressions in input order.

The step uses membrane, shell bending and solid elasticity. Pins retain
their rest positions. Each attachment acts as a damped spring with its own
`AttachmentSettings(stiffness=6000, damping=35)` defaults. Pass `settings=`
to `attach_vertex` to tune these in N/m and N s/m independently of collision
response. To reproduce a rollout that previously used custom contact stiffness
and damping for attachments, pass those values to each attachment. The forward
world enforces the point attachment as a constraint. The differentiable surface
contact model samples triangle corners and centroids against the rigid
shape's signed distance. The rigid body receives the opposite force, and
the deformable vertices share the reaction according to the sample's
barycentric weights. Analytic spheres, boxes and planes and sampled SDF
colliders use the same regularized normal and friction laws. Contact
sampling depends on mesh resolution. Use short timesteps for stiff
elastic materials and contacts.

`friction_scale` and `elasticity_scale` accept float32 scalar or
`(batch,)` expressions. An elasticity scale multiplies each deformable
body's declared Young's modulus for that environment. The following
example assumes the rigid state declarations and motor input from above.

.. code-block:: python

   vertices = len(model.deformable_rest_positions)
   y = tensor.input("soft_positions", (vertices, batch_size, 3))
   dy = tensor.input("soft_velocities", (vertices, batch_size, 3))
   elastic = tensor.input("elasticity_scale", (batch_size,))
   state = (x, q, v, w, y, dy)
   following = model.coupled_step(state, u, dt=1 / 600,
                                  friction_scale=friction, elasticity_scale=elastic)
   rollout = tensor.compile_rollout(device, state, u, following,
                                    parameters=(friction, elastic))
   torch_step = rollout.as_torch()
   tensorflow_step = rollout.as_tensorflow()

The forward AVBD world searches each triangle for a contact point. A small
sphere can touch a triangle between its corners and centroid, producing forward
contact while all four differentiable samples are outside the sphere.
The forward AVBD world and the differentiable step have separate contact
and integration algorithms. Gradients describe the semi-implicit rollout.

Point particles and neighbourhoods
-----------------------------------

`physics.Particles` owns packed float32 position and velocity tensors of
shape `(N, 3)`. Like the rod solver, it composes operations on a
`tensor.StreamGraph`. The graph below applies a repulsive force between
nearby points and advances them with semi-implicit Euler.

.. code-block:: python

   from hotfish import direct, physics, tensor

   device = direct.Device()
   points = physics.Particles(device, [(0, 0, 0), (.08, 0, 0)], mass=.1)
   index = points.index(radius=.1, query_radius=.12)

   def repulsion(pair):
       return 20 * (.1 - pair.distance)[:, :, None] * pair.delta

   graph = tensor.StreamGraph(device)
   nearby = index.query(graph)
   force = nearby.sum(repulsion)
   points.integrate(graph, graph.input(force), dt=1/480)
   step = graph.compile()
   step.run(device, 8)

Each query builds directed pairs. For an interaction between i and j, the
law returns the contribution to i. Reversing the pair gives the contribution
to j. The two leading axes of a pair expression enumerate particles and
neighbour slots. Use `pair.delta` for x[i] - x[j], `pair.distance` for its
length and `pair.relative(v)` for v[i] - v[j]. Self pairs are excluded.
Distinct particles can coincide, so guard divisions by distance.

`nearby.sum(law, *inputs)` gives a tensor with one row per particle.
The law builds a tensor expression from the pairs and the supplied tensor
buffers. Keep it side-effect free as the compiler can build it for different
tile widths. Use the same query for multiple sums before moving the particles.
For example, `samples/sph_bowl.py` computes a density sum, adds the self
contribution and wall correction, then supplies the resulting tensor and
particle velocities to a pressure and viscosity sum. Gravity and the bowl
projection are also tensor expressions. The projection callback accepts
proposed positions and velocities and returns the corrected pair.

The interaction radius is a strict cutoff on current centre distances.
The optional `query_radius` includes extra candidates. The GPU rebuilds the
spatial hash when any point moves at least half the difference between the
radii from its reference position. Equal radii rebuild on every query.
`physics.ParticleIndex(device, positions, radius)` can also index an existing
packed float32 position tensor independently of particle state.

The default cache holds 64 neighbours per point. The collider records the
length of each row so `sum` skips unused slots. If any row overflows,
`sum` recomputes the result on the GPU by scanning all pairs, using tiles
for large systems. This costs quadratic work. Size `cache_capacity` for
the peak number of neighbours within `query_radius`, including those
outside the interaction radius.
For raw access, `pairs, overflow = nearby.read()` returns the cached records
and a scalar uint32 expression. Use only entries where `pairs.active` is
one and check that `overflow` is zero before relying on completeness.

Compile once and use the resulting sequence with `run`, `submit` or `record`.
Wait for pending work before calling `points.reset()`.

Coupling particles to rigid bodies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Model.particle_contacts(state, positions, threshold=0, radius=0)` queries
each particle against every rigid collider in model order. Use a rigid or
coupled functional state and float32 world positions of shape
`(particles, batch, 3)`. For a single environment, `(particles, 3)` also
works with the packed storage of `Particles`.

The scalar fields of `ParticleContacts` have shape
`(bodies, particles, batch)`. Packed inputs omit the batch axis.
Vector fields have a final XYZ axis. All vectors are in world coordinates.

* `distance` is the signed distance from the particle centre to the surface,
  negative inside. `gap` subtracts the particle radius and any SDF margin.
* `active` is one where the gap is at most the threshold and the query
  is valid. SDF samples outside the grid or with a vanishing gradient are
  inactive. Pad the grid by at least the radius plus margin and threshold.
* `normal` points out of the rigid body. `point` is the particle centre
  projected along this normal to the surface. For a sampled field this is
  a local approximation.
* `arm` runs from the body's centre of mass to `point`. `velocity` is
  the body's linear velocity plus angular velocity crossed with this arm.
  Static bodies have zero surface velocity.

For example, a short-range damped repulsion against a free sphere can
be written as a tensor program.

.. code-block:: python

   model = physics.Model(gravity=(0, 0, 0))
   model.add_rigid(physics.Sphere(.2), mass=1)
   state = model.state_inputs()
   x = tensor.input("particles", (32, 3))
   v = tensor.input("velocity", (32, 3))
   dt, mass = 1/480, .01
   contact = model.particle_contacts(state, x, threshold=.01, radius=.025)
   speed = tensor.sum((v - contact.velocity) * contact.normal, axis=2)
   push = 100 * tensor.maximum(.01 - contact.gap, 0) + tensor.maximum(-speed, 0)
   loads = contact.couple(push[:, :, None] * contact.normal)
   next_v = v + (dt / mass) * loads.particles
   next_x = x + dt * next_v
   next_state = model.step_state(state, None, dt, forces=loads.forces, torques=loads.torques)

Supply `couple` with the force **on the particle** in each pair, matching
`normal` in shape. It masks inactive pairs and sums over bodies to produce
`loads.particles`. It sums the opposite forces and their moments at
`point` over particles for the rigid step. Each environment is independent.
When updating persistent buffers with a `StreamGraph`, use `graph.snapshot`
to preserve the particle force before writing the next rigid state.

The query is dense and intended for a small number of rigid boundaries.
Gradients flow through the contact geometry, force law and reductions
within a fixed active set. Threshold crossings, feature changes and SDF
cell boundaries can change the derivative. Use the active mask explicitly
for other sums such as the boundary contribution to SPH density.

Sparse particle loads
~~~~~~~~~~~~~~~~~~~~~

For a packed particle set and one rigid environment, use
``physics.ParticleRigidQuery`` to test swept bounding spheres on the GPU.
The sphere around each mass centre encloses every orientation. The
relative segment uses the current particle and rigid linear velocities
over ``dt`` seconds. Planes always qualify. The threshold expands the
candidate search and the current-pose active mask. A future crossing
alone does not apply a force.

.. code-block:: python

   query = physics.ParticleRigidQuery(graph, particles, model, state,
                                      threshold=.01, capacity=256, dt=1/480)
   def pressure(hit):
       strength = 100 * tensor.maximum(.01 - hit.gap, 0)
       return strength[:, :, None] * hit.normal

   loads = query.couple(pressure)
   ids, hit, overflow = query.read()

Each row of ``ids`` holds up to ``capacity`` particle indices for one body
in model order. Padding uses the particle count and has zero activity.
``query.counts`` stores the full row counts. The seven geometry fields
have the same meanings as in dense queries. The raw rows can be incomplete
on overflow. Both ``query.couple(law, *fields)`` and
``query.sum(law, *fields)`` automatically rerun dense reductions on overflow.
The latter returns one scalar per particle. Additional float32 particle
tensors are gathered for the law. For direct output, pass three distinct
destination tensors to ``couple`` as ``out=(particles_out, forces, torques)``.

Keep the input state fixed while recording these reductions. Reverse mode
retains the forward indices and overflow decision through checkpoint replay.
It differentiates geometry and the force law at fixed membership. The dense
fallback reserves temporary storage even when inactive.

Particle response and coupled stepping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`ParticleCoupling` advances a packed particle set and one rigid model in
the same graph. Supply the particle force in newtons, including any
particle gravity. A custom interaction can contribute both particle
forces and opposite rigid loads through `contacts.couple()`.

.. code-block:: python

   model = physics.Model()
   model.add_static(physics.Plane())
   model.add_rigid(physics.Sphere(.1), mass=.1, position=(0, 0, .25))
   points = physics.Particles(device, [(0, 0, .37)], mass=.001, radius=.01)
   system = physics.ParticleCoupling(points, model, solver=physics.AVBD(
       continuous=True, warm_start=True))
   graph = tensor.StreamGraph(device)
   hits = system.contacts(graph, threshold=.02)
   repulsion = 2 * tensor.maximum(0, .02 - hits.gap)
   loads = hits.couple(repulsion[:, :, None] * hits.normal)
   gravity = tensor.stack([tensor.Expr(0.), tensor.Expr(0.), tensor.Expr(-9.81)])
   system.step(graph, points.mass * gravity, 1/480, loads=loads, friction=.2)
   sequence = graph.compile()
   sequence.run(device, 8)

The step adds `loads.particles` once, integrates velocity, projects the
proposed positions and resolves approaching velocity relative to each
moving surface. The impulse includes normal restitution in [0, 1] and
Coulomb friction. Both coefficients default to zero. Simultaneous impacts
on a dynamic body share a conservative estimate of its inverse mass and
rotational response. Position correction alone adds no impulse. The
rigid solver receives the opposite impulses as average forces and torques
alongside the custom loads. The graph captures the particle results
before updating the rigid state. `system.reset()` restores both sides.

For thin obstacles set `sweep_steps` to a positive integer. This divides
particle drift into that many collision checks, in body order, using
constant rigid velocities. It unrolls the checks into the tensor program.
The default is one endpoint check. Choose a step short enough to resolve
the wall at the highest relative speed. The rigid `continuous` flag only
controls rigid pairs.

With a supplied AVBD solver, `system.world` holds the live forward state.
Omit `solver` for differentiable penalty contacts and packed rigid storage
in `system.rigid`. Use `system.state(graph)` to read either layout as a
`RigidState`. For functional rollouts, `physics.particle_step(model, state,
x, v, force, dt, mass=..., radius=...)` returns corrected positions,
velocities and the following model state. It accepts batched inputs.
`model.resolve_particles(state, proposed_x, proposed_v, dt, mass=...)`
exposes the projection separately and returns positions, velocities,
forces and torques. The proposed position is the end of a semi-implicit
drift. Gradients are local to the selected contacts and friction regime.

Forward worlds in tensor graphs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`world.graph_state(graph)` binds live state. Use `graph.snapshot()` to
retain old values across a step. Build a `tensor.Sequence()`, call
`world.append_step(sequence, dt, loads=loads.view)`, then insert it with
`graph.stage(sequence)`. This forward stage reserves maximum contact
capacity so the captured buffers stay valid and the rigid step cannot
roll back independently of the particle writes. Keep the world and inputs
alive through execution. Use the functional path for reverse mode.

`loads` is also an optional keyword on `step`, `submit` and `record`.
Supply packed float32 `(batch, bodies, 6)` rows containing world-space XYZ
force and torque about the centre of mass. The loads apply for every
substep of that call. Static and prescribed bodies ignore them.

Run `python samples/sph_bowl.py --duck` to watch the moving boundary
interact with SPH. The sample bakes the closed body mesh from `duck.blend`
into a local SDF. Pressure, viscous drag and collision impulses
act on both the water and the toy. One static open-shell SDF supplies
water proximity queries, particle collision response and direct rigid
contact with the duck. All decorative meshes follow the same pose.
To capture a frame without a window, run
`python samples/sph_bowl.py --duck --headless --frames 120 --output duck.ppm`.
Omit `--output` to time just the solver. Use ``--balls 16`` instead of
``--duck`` to drop 16 floating spheres. The ball count ranges from 1 to 32.
The sample uses sparse pressure and density queries for the balls and dense
queries for the enclosing glass and duck. After projecting particles against
the glass, one GPU workgroup per ball resolves impacts in order and adds the
opposite impulse to the ball's load. This shortcut assumes centred spheres
and frictionless impacts. The water still applies viscous drag and torque.

Use ``--density`` to multiply the number of particles per unit volume in
any bowl mode. For example, ``python samples/sph_bowl.py --balls 16 --density 2``
starts with 7,124 water particles. The default of 1 starts with 3,461.
The factor can be fractional and ranges from 1 to 8. At 8, particle spacing
halves along each axis. Each particle carries one eighth of the original mass,
so the water keeps its rest density. Higher settings also use a finer rendering
grid and more physics steps per frame.

Differentiating particle interactions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use `graph.compile_vjp` to differentiate a particle step through the pair
laws, the integrator and a tensor-based projection. For the example above,
the following computes how the first particle's final x coordinate depends
on both particles' initial positions and velocities.

.. code-block:: python

   from array import array

   x, v = points.positions, points.velocities
   seed, dx, dv = (tensor.Tensor(device, (2, 3), host_visible=True) for _ in range(3))
   seed.view.buffer.set_data(0, array("f", [1, 0, 0, 0, 0, 0]))
   evaluate = graph.compile_vjp([x], [x, v], [seed], [dx, dv])
   points.reset()
   evaluate.run(device)

For a rollout, build the query, reductions and integration inside
`with graph.repeat(steps) as step:` using `step` as the graph. Pass trainable
float32 tensors such as a viscosity coefficient to `nearby.sum` as additional
inputs and include them in `wrt`. Python constants remain fixed.

Gradients are piecewise. Each reverse step uses the neighbour order,
row lengths and overflow decision from its forward query, even with
checkpointing. These saved lists take space proportional to the number
of queries times the cache size. An overflowing query differentiates
the exact all-pairs sum. Selection at the cutoff is discrete. Keep pair
laws finite at zero distance, including on masked entries.

Surface contact and vertex block descent
----------------------------------------

The cloth OGC tutorial composes moving fields, self-contact and a colored
spring solve on a `tensor.StreamGraph`. Construct a surface from rest points
and triangle indices, then bind a spatial index to a packed float32 tensor
of current positions. Start from an intersection-free surface.

.. code-block:: python

   surface = physics.Surface(device, rest, faces)
   index = surface.index(positions, radius=0.03)
   barrier = physics.NormalBarrier(20000)
   friction = physics.Coulomb(0.65, speed=0.02)
   graph = tensor.StreamGraph(device)
   graph.stage(index.contacts(previous, dt, barrier, friction))
   blocks = physics.VertexBlock.unpack(graph.input(index.blocks))

This stage refreshes exact closest features using refitted bounding volume
trees and cached candidates. Eight GPU lanes share each query. When a
small set of vertices moves beyond the cache margin, the index marks
the new spatial cells of affected edges and faces. It rebuilds nearby
lists and lists belonging to the moved primitives. A hash collision can
cause an extra rebuild. Large changes trigger a full rebuild. A list
that overflows falls back to traversal.

The stage writes a force and six symmetric Hessian entries per vertex, scaled
by `dt**2`. It also saves the reference positions and minimum squared
distances, capped at the squared search radius. By default, pairs up to
2.5 times the force radius constrain motion, even when they contribute no
force. Set `query_radius` on `surface.index()` to change this range.

For mixed thicknesses, supply ``radii`` with one finite positive radius
per vertex in metres. At a closest pair, the solver interpolates each
side's radius using its barycentric weights and adds the two values.
It freezes these weights during each local solve. For this form,
``index.radius`` is twice the largest vertex radius, the minimum allowed
search radius. For the scalar form, ``radius`` remains the contact
distance for every pair. Both forms use geometric distances for
motion bounds and raw pair queries.

For the fused contact response, integer accumulators sum float32 terms
independently of the order in which GPU threads encounter contacts.
This uses 396 bytes of scratch space per vertex. If the total would
exceed 32 MiB, the index uses floating-point atomics instead. The order
of explicitly emitted contact pairs can still vary.

For a custom law, use the same traversal to emit closest features. The
following expressions reproduce the built-in response for a sufficiently
large pair buffer.

.. code-block:: python

   pairs = index.pairs(graph, capacity=4096, ogc=True)
   features = pairs.read(graph)
   normal_block, normal, load = barrier.response(features.delta, index.contact_distance(graph, features))
   motion = graph.input(positions) - graph.input(previous)
   tangential = friction.response(features.relative(motion), normal, load, dt)
   blocks = features.accumulate(normal_block + tangential, len(rest))
   graph.output(blocks.packed() * (dt * dt), index.blocks)

Each row holds four vertex IDs, signed interpolation weights, a closest-point
difference and a weight for near-parallel edges. Unused rows are zero.
`pairs.count` includes overflow. Check it against `pairs.capacity` before
relying on the enumeration. The fused `contacts` stage has no output cap.
Omit `ogc=True` to include raw closest features within the search radius.
Set `edge_edge=False` or `vertex_face=False` to select one feature type.

Add blocks with `+` and solve for the displacement with `block.solve()`.
The upper triangle is ordered xx, xy, xz, yy, yz, zz. For a custom potential,
`local_block(energy, position)` differentiates a vector of independent
per-row energies twice. Each energy must depend only on its own row of the
`(N, 3)` input. Differentiate before scattering to shared vertices.

.. code-block:: python

   x = graph.input(positions)
   offset = x - graph.input(target)
   energy = 0.5 * tensor.sum(offset * offset, axis=1)
   inertia = physics.local_block(energy, x)
   total = inertia + physics.VertexBlock.unpack(graph.input(index.blocks))
   trial = physics.floor_contact(total, x, graph.input(previous), height=0.009, friction=0.8)
   limited = physics.bound_displacement(graph.input(index.reference), trial,
                                        graph.input(index.squared_distances))
   graph.output(limited, positions)

For directed springs, `spring_block` clamps negative tangential curvature
under compression. `spring_sweep` fuses this response, unit inertia, lagged
blocks, floor friction and displacement limits in one dispatch per color.
Pad the neighbor table with self indices. Connected vertices must have
different colors so that each color can safely write in place.

For external obstacles, `SDFCollection` uploads local grids and prepares
the rigid poses for a frame slot. `SurfaceProjection` projects vertices,
edge samples and triangle centroids. Its `stage(slot, step, dt)` captures
the prepared candidate count and settings. Rebuild that stage when these
change, or use `record(frame, step, dt)` for dynamic poses. Apply
`index.bounds(candidate)` and then `index.commit(candidate)` to limit the
external correction against the latest surface.

For a horizontal floor, set ``floor`` to the minimum vertex height and
``floor_friction`` to its Coulomb coefficient. The default of zero allows
free sliding. The separate ``friction`` setting applies to the SDFs.
``floor_velocity`` gives the horizontal velocity of the floor in simulation
coordinates, in metres per second. It defaults to ``(0, 0)``. Friction
opposes motion relative to the floor, with a tangential impulse limited
by the coefficient times the normal impulse. A vertex landing partway
through a step keeps its pre-impact travel.

Divide and Truncate
-------------------

For a cloth simulation with a walking character, run the Python sample
from the repository root with Hotfish on your Python path.

.. code-block:: console

   python samples/cloth_dat.py
   python samples/cloth_dat.py --mode isotropic
   python samples/cloth_dat.py --stage fold
   python samples/cloth_dat.py --headless --frames 40

The headless run first compares sliding a point along a triangle with both
limiters. The visual sample uses the same OGC forces in both modes. Moving
signed distance fields supply the character's collision response.

`SurfaceIndex.truncate` implements the triangle-surface part of
`Divide and Truncate <https://arxiv.org/abs/2604.15513>`_ (Chen et al.,
SIGGRAPH 2026). Supply an initially intersection-free surface and a separate
packed float32 tensor of proposed absolute positions. Both tensors have
shape `(N, 3)`. This stage checks the straight trajectories from the current
positions to the proposals and writes the limited result back to the state.

.. code-block:: python

   index = physics.Surface(device, rest, faces).index(
       positions, radius=0.01, query_radius=0.08)
   candidate = tensor.Tensor(device, positions.view.shape)
   graph = tensor.StreamGraph(device)
   graph.output(graph.input(positions) + dt * graph.input(velocities), candidate)
   graph.stage(index.truncate(candidate, physics.DAT("planar", relaxation=0.9)))
   advance = graph.compile()

Planar DAT constructs a separating plane for every nearby vertex–face and
edge–edge pair, including pairs outside the force radius. The two sides
share the gap in proportion to their maximum approach speeds. Each vertex
takes the smallest allowed fraction of its proposed step across all planes.
Sliding parallel to a plane and moving away are unrestricted by that plane.
If a diagonal step would cross it, the entire trajectory is shortened.

Isotropic DAT limits motion in all directions using the nearest distance.
Both modes also cap travel at half the query radius times the relaxation
factor, with a small numerical margin. This protects against pairs outside
the search. Increase the query radius for larger proposed steps at the
cost of checking more pairs. The relaxation factor must lie between zero
and one, exclusive.

For a colored solve, copy the current state to a trial tensor, run
`spring_sweep` on the trial without `reference` or `squared_distances`, then
apply `index.truncate(trial, dat)` after all colors. Apply it again to
the SDF proposal before publishing positions and velocities. The limiter
covers linear surface motion. Curved rigid trajectories and tetrahedral
inversion constraints are outside this implementation.

Cosserat rods
--------------

Run `python samples/cosserat_rods.py` to pull an overhand knot tight.
The tracer on the rope turns with its material frames. Drag to orbit, or
use `--headless --frames 120` to report the final grip span and peak
axial strain across the segments.

`physics.Rods` implements the alternating GPU sweeps from
`Stable Cosserat Rods <https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/>`_
(Hsu et al., SIGGRAPH 2025). Positions are an `(N, 3)` float32 tensor.
Each directed segment has one unit quaternion in `orientations`, stored
as `(x, y, z, w)`. Its local z axis follows the segment at rest. A
position sweep solves for stretch and shear. An orientation sweep solves
for bending and twist with quasi-static frames and no angular inertia.
Set `refinements` on the orientation sweep for additional iterations of
the scalar multiplier solve.

.. code-block:: python

   from hotfish import physics, tensor

   dt = 1 / 120
   rest = [(i * .08, 0, 0) for i in range(21)]
   rods = physics.Rods(device, rest, density=.1, stretch=140, bend=.012,
                       pinned=[0], fixed_frames=[0])
   target = tensor.Tensor(device, (len(rest), 3))
   graph = tensor.StreamGraph(device)
   # For a dynamic step, add dt * velocity and dt**2 * acceleration here.
   graph.output(graph.input(rods.positions), target)
   with graph.repeat(5) as step:
       step.stage(rods.position_sweep(target, dt))
       step.stage(rods.orientation_sweep())
   solve = graph.compile()

Density is linear mass in kg/m. Stretch is the shared axial and shear
rigidity in N. Bend is the shared bending and torsional rigidity in N m².
Consecutive points form a strand by default. Pass `edges` as vertex pairs
for loops, branches or several strands. Each junction couples every pair
of incident frames. Pinned vertices and fixed frames keep the values
supplied by the caller. Use `set_pose(points)` to start from a deformed
shape while retaining the original rest lengths and relative rotations.

For contact, `rods.index(radius)` searches pairs of segments that share
no vertex, including contacts at free ends. The radius is the centerline
separation where repulsion starts. Choose it below the segment spacing
to avoid repelling nearby parts of a straight strand. The sample evaluates
barrier and friction blocks, sweeps into a separate trial tensor, applies
`index.truncate(trial)` and then updates the frames. DAT protects initially
disjoint centerlines against crossing. The barrier supplies soft thickness,
so the rendered tubes can still compress into one another.

Contact between cloth and rods
------------------------------

The poncho sample starts with the character's head through a cut neckline
and a reef knot already threaded around the waist. The rope starts
stretched, with a shorter rest circumference. Its own tension tightens
the loop. Extra velocity damping fades over the first 0.4 seconds
to absorb the initial recoil. The rope, waist and collar are unpinned
throughout.

After 1.10 seconds the character accelerates smoothly to 1.4 m/s over
0.7 seconds. The same speed curve advances the stride and the camera.
The hips shift over the supporting leg, rise at mid-stance and turn
against the upper body. Only the forward travel moves the camera, so
the weight transfer and the motion of the knot stay visible when orbiting.

The simulation runs in a frame translating with the walker. During
startup, the cloth and rope receive the opposite of the frame acceleration.
This keeps the collision grids close to the origin throughout the walk.
The renderer applies the forward translation to the character, cloth
and rope together, leaving the ground stationary. In the simulation frame
the floor therefore moves along +Y by the distance the character covers
each substep. The sample sets ``floor_velocity`` from that displacement
divided by the time step, including during acceleration. The floor friction
coefficient is 0.75. A dropped belt can slide to a stop while the walker
continues forwards.

The headless run reports tip separation, mean belt height, cloth–rope
contacts and contacts between the two bights of the knot. Counting only
contacts between opposite ends excludes close neighbours on one strand.

.. code-block:: console

   python samples/cloth_belt.py
   python samples/cloth_belt.py --headless --frames 150
   python samples/cloth_belt.py --check --frames 180

Both versions report the larger of the two median shoulder clearances
and the median distance from the belt centreline to the body. The latter
includes the rope radius. The ``--check`` option checks the last walking
frame against the bone grids. It requires both shoulder medians to be
at most 30 mm and the belt median at most 33 mm. Belt nodes and midpoints
around the waist must clear the body by at least the rope radius. The
knot and cloth must still contact the rope, and its average waist height
must stay between 1.13 and 1.30 m for this character.

Pattern and material
~~~~~~~~~~~~~~~~~~~~

The two flat quadratic patterns have flared hems and a neck cutout.
The curved starting positions fit around the character. The waist loop
starts just below the armholes so that it clears the flaring panel edges.
Only the flat patterns define the rest metric, bending and mass. Together
they weigh 0.392 kg at 320 g/m².

The illustrative woven fabric uses warp and weft stiffnesses of 600 and
850 N/m. At 2% Green strain the corresponding second Piola resultants
are 12 and 17 N/m. A shear of 0.1 gives 0.2 N/m. Unit-square strip
tests check these loads against the integrated forces.

The yarns resist stretching but can rotate in shear. Under compression
the fabric can buckle into wrinkles smaller than the spline grid. To
approximate this behaviour the sample uses a shear modulus of 2 N/m
and compression moduli of 0.6 and 0.85 N/m. This lets the panels fold
over the arms without supporting a stiff arch. The warp, weft and twist
rigidities are 0.000035, 0.000060 and 0.000040 N m respectively. The
membrane and bending damping times are 5 and 3 ms. These values describe
a synthetic material. For a particular textile, fit the coefficients to
measured strip, shear and bending tests.

The panels share shoulder controls outside the neckline. The adjacent
rows have matching knot spacing. Projecting each triple of controls
onto ``a - 2*b + c = 0`` with inverse-mass weights matches the cross-seam
derivatives. The starting surfaces slope down over the arms. Each flat panel
narrows from 70 cm across the shoulders to 52 cm at the waist, reducing
excess material under the belt. Gravity and contact with the moving
character determine how the collar and sleeves sit. Below the armholes the panels share
the side controls but can crease along the seam. This keeps both
thighs inside the flared hem without attaching the cloth to either leg.

Coupled sweeps
~~~~~~~~~~~~~~

Contact uses a 25 by 33 interval grid per panel. At each shared shoulder
or side sample, both flat patterns contribute to the rest area. The render
grid has 45 by 72 intervals and uses analytic normals.

Combine the collision samples and rope vertices in one position tensor.
Offset the rod indices by the number of distinct samples. The same index
handles cloth self-contact, strand self-contact and contact between them.

.. code-block:: python

   offset = len(grid.points)
   segments = [(offset+a, offset+b) for a, b in rods.edges]
   surface = physics.Surface(device, grid.points + rope_points, grid.faces, segments=segments)
   radii = [.003]*offset + [.009]*len(rope_points)
   index = surface.index(current, radii=radii, query_radius=.046)
   graph.stage(index.contacts(previous, dt, physics.NormalBarrier(3400),
                              physics.Coulomb(.75, .008)))

This gives contact distances of 6 mm between cloth layers, 12 mm between
cloth and rope and 18 mm between strands. The waistband uses
34 intervals so that each edge stays longer than a diameter at rest. This
keeps nearby segments along the waist from resisting the cinch. The two
loops can still press against one another and resist sliding by friction.

The cloth rows of `index.blocks` contain forces and local stiffness blocks
scaled by the squared time step. The transpose of the spline basis returns
sample forces to the controls. The same weights distribute stiffness by
summing the contact matrix rows into diagonal blocks. Combine these with
the spring and inertia blocks at each shared control. The call to
``fabric_solve`` then includes inter-control shell stiffness across both
panels. Contact terms remain local approximations. The rod
solver consumes its rows in ``position_sweep``.

Each 1/360 s substep starts with inertial transport of the cloth. Gravity
enters the force balance. Linear air resistance of 3.5 N s/m³ acts per
unit area. The first sweep predicts that nearby rope segments move
together at the mean velocity of the strand. Starting with a shared
velocity lets friction hold the knot without arresting its translation.
The estimate blends back to free flight as separation increases. Each
vertex retains its own inertial target throughout the solve.
Three sweeps re-evaluate the elastic blocks, contact and Coulomb friction,
update the strand, and project against the moving character. The simultaneous
control solve uses a relaxation factor of 0.35 and the rope uses 0.8.
The previous position and inertial target stay fixed until the last sweep.

The sample uses isotropic motion bounds. Each control takes the tightest
bound of all samples it influences. Since the spline weights are nonnegative
and sum to one, the updated samples stay within their own bounds. The
sample recomputes collision positions after every control update.
The ``groups`` argument of ``bound_displacement`` advances each seam
triple by its smallest safe fraction, preserving tangent continuity.

`SurfaceProjection` queries the moving character at the cloth triangles
and rope segments. Each projection pass evaluates an edge midpoint or
triangle centre once for all its incident vertices. With a finite query
region and up to 32 bone grids, a 16 × 16 × 16 grid of field masks
culls distant bones across the prepared poses. Samples outside the
region check every field.

Transfer the cloth displacement and velocity change
back with the transpose basis, weighting by the rest area at each sample
and dividing by the accumulated area at each control. Resample the
resulting displacement and transfer the remaining correction along
the contact normal once more. Weight this residual by the area in
contact, with a denominator of at least 15% of the full support area.
This keeps a small patch of contact near a free edge from being diluted
by the neighbouring samples and limits amplification at tiny weights. Transferring just
these changes preserves folds in regions without contact. The character
follows the prescribed animation and receives no reaction.

Checking accuracy and cost
~~~~~~~~~~~~~~~~~~~~~~~~~~

With NumPy installed, run the short comparison or extend it into the walk.

.. code-block:: console

   python samples/benchmark_poncho.py
   python samples/benchmark_poncho.py --frames 90 --check-repeatability

Each case runs in a fresh process. The optional repeatability check
requires exact equality of the final float32 control positions for the
default, repeat and higher display resolution cases. It compares runs on
one device and driver. Knot insertion preserves the initial surface and the
flat patterns. Each run evaluates the final surface on the same 61 by 89
parameter grid on each panel. RMS is the root mean
square distance to the indicated comparison case. Depth measures the
largest sampled penetration into any animated bone grid. Deficit also
counts encroachment into the 8 mm clearance. The seam columns report
the maximum gap and angle between cross-seam derivatives. These checks
sample one instant and cannot exclude intersections between samples.

Timing includes six substeps, evaluating the display vertices and normals,
submission and waiting. It excludes initialisation, the first frame,
rasterisation and diagnostic readback. RSS is peak process memory in MiB
where available. A discrete GPU's dedicated memory is outside this measure.

One 90-frame run of the unpinned garment with the earlier in-place walk
and the Release build on a shared RTX 4090 gave the following medians over 89 warm frames. Other
GPU tests ran concurrently during part of this comparison. The repeat used the default
settings in a separate process. The render case increased the display grid to 90 by 144.
The last three cases used a 40 by 56 collision grid.

.. list-table::
   :header-rows: 1

   * - Case
     - Controls
     - Contact samples
     - ms/frame
     - RSS (MiB)
     - Clearance deficit (mm)
     - RMS (mm) and reference
   * - Default
     - 782
     - 1,724
     - 52.52
     - 612.3
     - 2.287
     - 23.019 vs contact
   * - Repeat
     - 782
     - 1,724
     - 46.61
     - 585.5
     - 2.287
     - 0.000 vs default
   * - Render
     - 782
     - 1,724
     - 44.78
     - 597.0
     - 2.287
     - 0.000 vs default
   * - Contact
     - 782
     - 4,604
     - 64.78
     - 615.7
     - 1.150
     - 22.142 vs fine
   * - Medium
     - 2,884
     - 4,604
     - 75.02
     - 621.1
     - 1.666
     - 33.439 vs fine
   * - Fine
     - 6,306
     - 4,604
     - 51.73
     - 649.9
     - 1.999
     - Reference

At frame 90 all cases had zero sampled body penetration, zero measured
gap between panels at the shoulder seam and a tangent mismatch below
0.01 degrees. Mass stayed at 0.3921 kg. The default, repeat and render
cases had identical final control positions. On the denser collision
grid, the medium control grid differed more from the finest run than
the coarse one. These results do not establish convergence.

A separate test with the earlier open-sided pattern alternated frames
of the original and optimised Release builds on the same busy GPU.
The median default frame fell from 88.3 to 60.4 ms. Both builds
used six substeps per frame, three sweeps per substep and four PCG
iterations per sweep. Timing differences between independently run
cases can reflect other work on the host.

Differentiating rod and cloth sweeps
------------------------------------

Run the cantilever example to fit bending rigidity from a measured tip
height. It compares the first gradient against a central finite difference
and then uses the derivative to update the stiffness.

.. code-block:: console

   python samples/inverse_rods.py
   python samples/inverse_rods.py --implicit

The default differentiates the actual colored sweeps. The implicit version
runs more iterations and uses a fixed-point adjoint at convergence. See
:doc:`tensor` for the two gradient conventions and checkpoint storage.

`position_sweep` and `orientation_sweep` register backward kernels on
`StreamGraph`. They propagate derivatives to positions, material frames,
rest orientations, inertia targets, supplied contact blocks and the two
entries of `rods.material` (stretch and bend). Topology, lengths, mass,
time step, pins and the color order are fixed. The derivative follows
the selected quaternion pole and tangent transport branch.

`spring_sweep` uses the fused kernel in the forward pass. Its reverse
rule reconstructs the colored update with differentiable spring, inertia,
floor, contact and optional motion-bound expressions. To differentiate
self-contact, use the composed response example above with
`index.pairs(graph, capacity=4096, ogc=True, differentiable=True)`.
This query keeps its motion bounds private. It differentiates closest-point
weights, separation and near-parallel attenuation while holding pair IDs,
support and ownership fixed. Parallel enumeration order is saved across
checkpoints. Check `pairs.count` for overflow. Contact transitions and
changes of closest features can produce discontinuous derivatives.

For a barrier with optional friction, `index.contact_blocks(graph, previous,
dt, barrier, friction, capacity=4096)` builds this differentiable response
for the whole surface and writes `index.blocks`. It returns the pairs for
overflow checking. This also works for mixed cloth and rod contact.

The fused `index.contacts`, DAT truncation, sampled obstacle projections
and the stateful AVBD world still provide forward simulation only.
A graph containing one of these opaque stages cannot compile a VJP.
The inverse example uses a free cantilever without contact.

.. automodule:: hotfish.physics
