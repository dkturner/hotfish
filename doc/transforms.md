# Place a point and a direction in world space

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Suppose a model's tip is one unit along its local X axis. Turn the model a
quarter turn around Z and place its origin at world position (3, 4, 0).
The tip should end up at (3, 5, 0), pointing along positive Y.
Use `<hotfish/linalg.hpp>` and `<numbers>` for these blocks inside `main()`.

## Compose the model matrix

```cpp
using namespace hotfish::linalg;
const float quarterTurn = std::numbers::pi_v<float> / 2;
const auto rotation = rotationFromAxisAngle(0, 0, 1, quarterTurn);
const auto placement = translate(Mat4f::I(), 3, 4, 0);
const auto model = placement * rotation;
```

With a column vector on the right, the rightmost matrix acts first.
The rotation therefore happens in model space. Reversing the product also
rotates the translation, swinging the model's origin around the world origin.
Matrices store columns contiguously. In `model[column][row]`, column 3
contains the translation of an affine transform.

## Transform the tip and its heading

```cpp
const auto tip = model * Vec4f{1, 0, 0, 1};
const auto heading = model * Vec4f{1, 0, 0, 0};
const auto localTip = affineInverse(model) * tip;
```

The fourth component controls the contribution of the translation column.
The tip includes that offset. The heading comes out approximately (0, 1, 0, 0).
The inverse takes the world-space tip back to (1, 0, 0, 1). Allow for small
floating-point errors when comparing the results. Use `affineInverse` for a
rotation with orthonormal axes plus a translation. A scaled or sheared basis
requires a different inverse calculation.

## Use the orientation on its own

```cpp
const auto turn = quaternion(Vec3f{0, 0, 1}, quarterTurn);
const auto forward = qrot(turn, Vec3f{1, 0, 0});
```

The quaternion stores (x, y, z, w), with the scalar component last. Here
`forward` matches the first three components of `heading`. Use a unit
quaternion for `qrot` and a nonzero axis when constructing it. To draw with
the same orientation and placement, pass `model` as the second argument to
a drawable's `draw` method in the [scene walkthrough](scene.md).
