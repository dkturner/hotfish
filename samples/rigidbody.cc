// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>

#include <charconv>
#include <iostream>

using namespace hotfish;
using namespace hotfish::linalg;
using namespace hotfish::scene;

int main(int argc, char* argv[]) {
    int frames = 0;
    if (argc == 3 && std::string_view(argv[1]) == "--frames") {
        auto count = std::string_view(argv[2]);
        auto result = std::from_chars(count.begin(), count.end(), frames);
        if (result.ec != std::errc{} || result.ptr != count.end() || frames <= 0)
            throw std::invalid_argument("expected a positive frame count");
    } else if (argc != 1) {
        throw std::invalid_argument("usage: rigidbody [--frames count]");
    }

    auto window = Window::create(validationEnabled, "Hotfish Tensor | Rigid Body");
    Scene scene;
    auto cube = geom::PolygonMesh::cuboid();
    cube.corners.addProperty("normal", cube.calculateCornerNormals());
    auto mesh = scene.add<Mesh>(std::make_unique<geom::PolygonMesh>(cube));
    auto material = scene.builtinTechnique("pbr")->createMaterial();
    material->params().member<RGBA>("baseColorFactor") = RGBA(0.16f, 0.45f, 0.9f, 1);
    auto body = scene.add<Apply>()->set(material)->then(mesh);
    auto sky = scene.add<Horizon>(scene.add<Material>(scene.builtinTechnique("skybox")));

    auto positions = mesh->getVertexStream("position");
    const auto count = static_cast<uint32_t>(positions->bytesRemaining() / (3 * sizeof(float)));
    const tensor::Shape shape{count, 3};
    tensor::Tensor x(*window, shape), v(*window, shape), f(*window, shape);
    tensor::Tensor m(*window, {count, 1});
    tensor::Tensor nextX(*window, shape), nextV(*window, shape);
    x.view().region().buffer->setData(0, positions.get());
    std::vector<float> velocity(count * 3);
    for (uint32_t i = 0; i < count; ++i)
        velocity[3 * i + 2] = 6.0f;
    v.view().region().buffer->setData(velocity.begin(), velocity.end());
    std::vector<float> mass(count, 1.0f);
    m.view().region().buffer->setData(mass.begin(), mass.end());

    // A custom shader produces an input that the compiled tensor program consumes.
    const auto forceShader = Shader::compile(R"glsl(
#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) writeonly buffer Force { float values[]; } force;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < force.values.length())
        force.values[i] = i % 3u == 2u ? -9.81 : 0.0;
}
)glsl", ShaderType::compute);
    auto* forcePipeline = window->addComputePipeline(forceShader, 1);
    const std::array forceBindings{ComputeBinding{f.view().region(), ComputeAccess::write}};

    const auto position = tensor::input("position", shape);
    const auto speed = tensor::input("velocity", shape);
    const auto force = tensor::input("force", shape);
    const auto weight = tensor::input("mass", {count, 1});
    const auto dt = tensor::parameter("dt");
    const auto nextSpeed = speed + dt * force / weight;
    const auto nextPosition = position + dt * nextSpeed;
    auto integrate = tensor::compile(*window, std::array{position, speed, force, weight, dt},
                                     std::array{nextPosition, nextSpeed});

    auto builder = scene.addRenderer();
    auto skyId = builder->addDrawable(sky);
    auto cubeId = builder->addDrawable(body);
    builder->bindVertexBuffer(mesh, "position", nextX.view().region());
    auto renderer = builder->create(window.get());
    renderer->camera(Vec3f(2, -5, 2.5f), Vec3f(0, 0, 0.4f), Vec3f(0, 0, 1));
    auto* background = renderer->drawable(skyId);
    auto* drawable = renderer->drawable(cubeId);

    const auto start = std::chrono::high_resolution_clock::now();
    const std::array outputs{nextX.view(), nextV.view()};
    for (int frameNumber = 0; !window->shouldClose() && (frames == 0 || frameNumber < frames); ++frameNumber) {
        window->pollEvents();
        DrawScope frame(window.get());
        const std::chrono::duration<float> elapsed = frame->timestamp() - start;
        const float step = 0.3f * (1 - std::cos(elapsed.count() * 3));
        frame->dispatch({forcePipeline, forceBindings, {}, {(count * 3 + 63) / 64, 1, 1}});
        const std::array<tensor::Argument, 5> inputs{x.view(), v.view(), f.view(), m.view(), step};
        integrate.record(*frame, inputs, outputs);
        background->draw(frame);
        drawable->draw(frame);
    }
    window->waitIdle();
}
