# Give a mesh a parameterized shader

<!-- Copyright (c) 2026 David Turner
     SPDX-License-Identifier: Apache-2.0 -->

Build a technique for a solid-colored cube. The graph defines the shading
calculation once. Each material supplies its own tint. Include
`<hotfish/scenegraph.hpp>` and use these blocks in `main()`.

## Declare the mesh input and the fragment result

```cpp
using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::shader;
Scene scene;
ShaderGraph shader;
shader.frag(shader.param<RGBA>("tint"));
VertexParameters inputs{VertexParameter::position()};
auto definition = shader.compile(inputs);
```

The mesh provides positions in object space. The graph compiler supplies the
usual vertex position transform from that input. The fragment stage reads
one RGBA material parameter, so the cube will appear uniformly colored even
without lights or normals.

## Bind the material layout

```cpp
auto layout = PipelineConfiguration::builtIn();
layout.parameters.add<RGBA>("tint");
auto* technique = scene.addTechnique(definition, layout);
RGB linear = sRGB{0.25f, 0.65f, 0.85f};
auto values = DynamicGLSLStruct::make(def<RGBA>("tint") <= RGBA{linear, 1});
auto* blue = scene.add<Material>(technique, values);
```

Use the same name and type for the shader lookup, the field in the pipeline
layout, and the material value. Here the authored sRGB
swatch is converted to linear RGB before it becomes a shader input. To make
a second tint, create another material with the same technique and different
values. Set those values before compiling the render graph.

## Draw the cube

```cpp
auto geometry = std::make_unique<geom::PolygonMesh>(geom::PolygonMesh::cuboid());
auto* mesh = scene.add<Mesh>(std::move(geometry));
auto* root = scene.add<Apply>("Blue cube")->set(blue)->then(mesh);
auto window = Window::create();
auto [renderer, cube] = scene.createDrawables(window.get(), root);
renderer->camera(linalg::Vec3f{2, -3, 2}, linalg::Vec3f{0, 0, 0}, linalg::Vec3f{0, 0, 1});
while (!window->shouldClose()) {
    window->pollEvents();
    DrawScope frame(window.get());
    cube->draw(frame);
}
window->waitIdle();
```

`Apply` selects the material for the mesh in its subtree. If a more complex
graph fails to compile, inspect `definition.dotGraph()` after the input
compilation succeeds. It shows the nodes and connections that reached each
stage. To inspect the shader source for a particular pipeline layout, bind a
stage from `definition.stages` with `stage.bind(layout)` and call `glsl()` on
the result. The [built-in techniques](https://github.com/dkturner/hotfish/blob/main/hotfish/techniques.cc)
show how the same steps bind UVs, textures, normals and roughness for PBR.
