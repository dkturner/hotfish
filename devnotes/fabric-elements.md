# Tensor material laws for spline shells

A material callback constructs a scalar energy density per unit rest area. The model records the expression when the law is set. It needs no callback or Python interpreter at simulation time. Both execution paths consume that graph.

```cpp
using namespace hotfish;
using namespace hotfish::physics;

Model model;
auto panel = geom::BSplineSurface::rectangle(1.f, .7f, {4, 4}, {3, 3});
FabricMaterial fabric;
fabric.warpBendingStiffness = .00035f;
fabric.weftBendingStiffness = .00060f;
fabric.twistStiffness = .00040f;
fabric.bendingDamping = .003f;
fabric.warpCompressionStiffness = 300.f;
fabric.weftCompressionStiffness = 425.f;
auto cloth = model.addShell(panel, fabric);
model.pinEdge(cloth, PanelEdge::uMin);
model.setFabricEnergy(cloth, [](const FabricStrain& s, const FabricCoefficients& m) {
    auto base = s.energy(m);
    auto e2 = s.warp * s.warp;
    return base + m.warp * e2 * e2;
});
auto state = model.stateInputs();
auto field = tensor::input("moduli", {model.fabricPointCount(cloth), 12});
auto next = model.fabricStep(*state.deformable, .01f, 1, FabricInputs{.material = field, .linearIterations = 4});
```

The callback sees scalar strains and unit area. Outside the callback, `Model::fabricStrain` returns vectors and actual integration weights. `Model::fabricEnergy` integrates the stored energy once. Quadrature uses four points per nonempty span per direction, with u varying fastest.

`FabricMaterial::coefficients()` returns the twelve field columns in order.

| Columns | Values | Units |
| --- | --- | --- |
| 0–2 | Warp tension, weft tension, shear | N/m |
| 3 | Isotropic bending | N m |
| 4 | Membrane damping | s |
| 5 | Warp–weft coupling | N/m |
| 6 | Bending damping | s |
| 7–9 | Warp bending, weft bending, twist | N m |
| 10–11 | Warp compression, weft compression | N/m |

`World::setFabricMaterial` accepts one material or one per point and preserves the rest masses and grain frame. The original six-column tensor fields still work. The defaults use the same moduli for tension and compression, inherit all three rigidities from isotropic bending and disable bending damping. The built-in law selects the tensile modulus at zero Green strain. The squared coupling must fit within the product of the smallest modulus in each direction.

## Objective damping

Let `s` contain the metric strains and curvature changes, `s0` their values at the start of the substep and `E` the stored energy density. For each group G (membrane or bending), form `sG` by replacing just that group in `s0` with the current values. For relaxation time τ and step size h, add the following potential to the solve.

```text
(τ / h) [ E(sG) − E(s0) − ∇E(s0) · (sG − s0) ]
```

Terms constant in the unknowns can be dropped. For a quadratic law this measures the squared strain change weighted by stiffness. For nonlinear laws the derivative uses the stress increment with the other group held at its previous value. Rigid rotations and translations preserve both fundamental forms, so they contribute no damping force.

## Coupled solve

At each quadrature point the active control has a three-component virtual displacement. Basis derivatives map that displacement to first and second surface derivatives. Differentiating the normalized cross product includes the change of normal in the bending term. Gauss–Newton linearizes the strains at the current iterate. The exact tangent retains geometric stiffness.

* `Model::fabricBlocks` gives the negative gradient and symmetric diagonal blocks, scaled by h². The packed upper triangle is xx, xy, xz, yy, yz, zz.
* `Model::fabricTangentProduct` perturbs all the controls along a search direction scaled by one scalar. The mixed derivative with respect to the active control and that scalar gives one row of the full tangent product. This captures neighbouring controls without storing a global matrix.
* `Model::fabricSolve` adds external blocks such as inertia and returns a displacement. A shared control mapping sums incident panel contributions before solving. Supply the combined external mass at shared rows.
* Each nonlinear sweep uses preconditioned conjugate gradients (PCG) with shifted 3×3 diagonal blocks as the preconditioner. Non-positive curvature stops the iteration, falling back to the preconditioned residual on the first direction. `AVBD::fabricLinearIterations` and `FabricInputs::linearIterations` default to four. More inner steps trade time for linear accuracy.
* Hard anchors freeze controls. Compliant pins and seams use accumulated multipliers after the elastic solve. Independent point anchors can be batched. Overlapping rows retain declaration order.

## Execution paths

**World** inlines scalar tensor expressions in GPU schedules. In `hotfish/element_schedule.glsl` mode 5 reduces incident gradients and diagonal blocks by control, mode 6 applies the tangent, and modes 7 and 8 handle PCG reductions and updates. The schedule also transfers sampled contacts, projects constraints and updates velocities.

**Functional steps** use gather, reduction, scatter and materialized tensor expressions. Supply `(controls, batch, 3)` positions and velocities. PCG computes independent dot products per instance. Each call represents one substep. Match the world's substep duration and both iteration counts for comparisons. The resulting fields work with `tensor::vjp` and `tensor::Rollout`, including checkpoint replay. The graph expands with iterations and panel count. Compile once and reuse it. Functional steps require a spline-only model. They accept externally computed control-position corrections and velocity impulses. Collision search and two-way rigid coupling remain in the stateful world.

## Verification

Run `api_tests`, `tests/splines.py` and `tests/tensor_interop.py torch`. The tests check rigid-motion invariance, directional coefficients, the tangent against central differences, PCG against a small dense solve, functional and world agreement, and material, pin and rollout gradients.

For a trajectory regression check use the same material law, solver settings, adapter and thread allocation for both builds.

```sh
python tests/fabric_benchmark.py --frames 24 --save /tmp/reference.npz
python tests/fabric_benchmark.py --frames 24 --compare /tmp/reference.npz
```

The benchmark measures four sweeps and three substeps per frame, including position readback. It checks every coordinate against a 20 μm absolute tolerance. Initial world creation includes runtime shader compilation and is excluded from the frame timings.
