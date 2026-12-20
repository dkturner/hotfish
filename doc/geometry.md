# Cut a solid and sample its surface

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Start with two overlapping cubes and keep the material they share. The
@ref topo_primitives "geometry namespace guide" illustrates how vertices,
corners, edges, loops and polygons fit together. Here those structures
let you edit a closed solid and carry its surface attributes into a triangle
mesh. Include `<hotfish/geometry.hpp>`, `<iostream>` and `<stdexcept>`.
Use the blocks below in order inside `main()`.

## Check the operands and intersect them

```cpp
using namespace hotfish::geom;
auto left = PolygonMesh::cuboid();
auto right = left.edit().translate({0.5f, 0, 0}).finish();
for (const auto* mesh : {&left, &right}) {
    auto report = mesh->validateSolid();
    if (!report.valid())
        throw std::runtime_error(report.issues.front().message);
}
auto overlap = (left.edit() & right).finish();
std::cout << overlap.signedVolume() << '\n';
```

Each cube has side length 1. Their intersection spans X from 0 to 0.5 and
has volume 0.5. Starting an edit takes a working copy, and each operation
returns a new edit. Keep its return value. Call `finish()` once on the edit
whose mesh you want. The original cube is still available for another cut.

Solid operations require a closed, consistently oriented boundary. An
open sheet can be a valid surface mesh while failing this check. For imported
geometry, inspect the reported issue and face indices before choosing a
repair. Use `meshBoolean` when you need the source operand and face of each
output face, for example to select newly cut faces in an editor.

## Produce triangles and a distance field

```cpp
auto triangles = overlap.toTriangleMesh();
std::cout << triangles.numTriangles() << " triangles\n";
auto field = SignedDistanceField::fromMesh(triangles, 0.05f, 0.15f);
auto inside = field.sample({0.25f, 0, 0});
auto outside = field.sample({0.60f, 0, 0});
std::cout << inside.distance << ' ' << outside.distance << '\n';
auto expanded = field.toMesh(0.05f);
```

Triangulation splits render vertices where corner attributes differ, so two
vertices can occupy the same position on a UV seam. Use the polygon mesh when
an edit depends on face adjacency. Use the triangle mesh for consumers such
as a [physics shell](physics.md).

The field uses 0.05 world units between grid samples. The point inside the
overlap gives a negative distance and the point beyond its right face gives
a positive one. Padding extends the sampled region past the surface so that
the expanded level fits inside the grid. Finer spacing captures smaller
features and increases the number of samples along all three axes.
