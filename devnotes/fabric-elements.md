# Tensor material laws for spline shells

A material callback constructs a scalar energy density per unit rest area. The model records the expression when the law is set. It needs no callback or Python interpreter at simulation time. Both execution paths consume that graph.

```cpp
using namespace hotfish;
using namespace hotfish::physics;

Model model;
auto panel = geom::BSplineSurface::rectangle(1.f, .7f, {4, 4}, {3, 3});
auto cloth = model.addShell(panel);
model.pinEdge(cloth, PanelEdge::uMin);
model.setFabricEnergy(cloth, [](const FabricStrain& s, const FabricCoefficients& m) {
    auto base = s.energy(m.warp, m.weft, m.shear, m.bending, m.coupling);
    auto e2 = s.warp * s.warp;
    return base + m.warp * e2 * e2;
});
auto state = model.stateInputs();
auto field = tensor::input("moduli", {model.fabricPointCount(cloth), 6});
auto next = model.fabricStep(*state.deformable, .01f, 1, {.material = field});
```

The callback sees scalar strains and unit area. Outside the callback, `Model::fabricStrain` returns vectors and actual integration weights. `Model::fabricEnergy` applies the law over these points and integrates once. The six field columns are warp, weft, shear, bending, damping and coupling. `World::setFabricMaterial` accepts one material or one per point and preserves the rest masses and grain frame. Quadrature uses four points per nonempty span per direction, with u varying fastest.

## Local assembly

At each quadrature point the active control has a three-component virtual displacement. Basis derivatives map that displacement to the first and second surface derivatives. Differentiating the normalized cross product includes the change of normal in the bending term.

* `tensor::elementDerivatives` returns a gradient and row-major upper triangle. For XYZ displacements the order is xx, xy, xz, yy, yz, zz.
* Gauss–Newton linearizes the strains at zero virtual displacement. The exact tangent retains geometric stiffness. Damping adds a membrane strain-rate term. A diagonal shift regularizes indefinite local systems after inertia is added.
* `tensor::mapElements` broadcasts a scalar subgraph over a set of elements. Each colour contains at most one control per quadrature point. The solver sums contributions by control index, solves a symmetric 3×3 block and makes its result visible to subsequent colours.
* Hard anchors freeze controls before the first colour. Compliant pins and seams use accumulated multipliers after the elastic sweeps. Independent point anchors can be batched. Overlapping rows retain declaration order.

## Execution paths

**World** inlines the tensor compiler's scalar expressions in two GPU schedules. The elastic dispatch assigns a workgroup to a control and reduces incident quadrature blocks in shared memory. The other schedule transfers sampled contacts, projects constraints and updates velocities. The GLSL in `hotfish/element_schedule.glsl` handles indexed storage, workgroup synchronization, rigid feedback and overflow rollback. The world retains existing submission, frame recording and batched collision behaviour.

**Functional steps** use gather, reduction, scatter and materialized tensor expressions. Supply `(controls, batch, 3)` positions and velocities. Each call represents one substep. Match the world's substep duration and iteration count for comparisons. The resulting fields work with `tensor::vjp` and `tensor::Rollout`, including checkpoint replay. The graph expands with iterations and panel count. Compile once and reuse it. Functional steps require a spline-only model. They accept externally computed control-position corrections and velocity impulses. Collision search and two-way rigid coupling remain in the stateful world.

## Verification

Run `api_tests`, `tests/splines.py` and `tests/tensor_interop.py torch`. The tests compare the functional solver with recorded material equations in a world, including a batched creased seam. They compare material, pin and rollout gradients with central differences.

To reproduce a trajectory comparison, run the same script against the reference installation (commit `c29201b`) and the new installation on the same adapter. Use release builds and the same thread allocation.

```sh
python tests/fabric_benchmark.py --frames 24 --save /tmp/reference.npz
python tests/fabric_benchmark.py --frames 24 --compare /tmp/reference.npz
```

The benchmark measures four sweeps and three substeps per frame, including position readback. It checks every coordinate against a 20 μm absolute tolerance. In three paired Linux runs with Mesa software Vulkan and four worker threads, the median of the warm frame medians was as follows.

| Degree | Spans | Reference | Tensor elements |
| --- | --- | ---: | ---: |
| 2 | 4 × 4 | 2.59 ms | 1.92 ms |
| 3 | 4 × 4 | 5.82 ms | 4.16 ms |
| 3 | 10 × 10 | 16.19 ms | 10.09 ms |

Peak coordinate differences stayed below 5 μm. Initial world creation includes runtime shader compilation. These timings are specific to software Vulkan and exclude that initial cost.
