// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/canvas.hpp>
#include <hotfish/physics.hpp>
#include <hotfish/ray.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/tensor.hpp>

#include <array>

int main() {
    hotfish::scene::Scene scene;
    hotfish::canvas::Canvas canvas;
    canvas.add<hotfish::canvas::Text>().content = "${message}";
    if (canvas.bindingRequirements().size() != 1)
        return 1;

    auto device = hotfish::Device::create(true);
    hotfish::RayScene rays(*device, true);
    rays.addInstance(hotfish::RayGeometry::sphere({0.f, 0.f, 0.f}, 1));
    rays.build();
    if (rays.native() || rays.glsl().empty()) return 2;
    hotfish::physics::Model model;
    model.addStatic(hotfish::physics::Plane{});
    hotfish::physics::AVBD solver;
    solver.continuous = solver.warmStart = true;
    auto world = model.compile(*device, solver);
    hotfish::tensor::Sequence steps;
    world->appendStep(steps, 0.01f);
    steps.run(*device);
    if (world->collisionStatus().rolledBack || world->retryOverflow(.01f)) return 3;

    const auto x = hotfish::tensor::parameter("x");
    auto program = hotfish::tensor::compile(*device, std::array{x}, std::array{x * 2.0f});
    hotfish::tensor::Tensor result(*device, {}, hotfish::BufferUsage{} | hotfish::BufferUsageFlag::Shared);
    const std::array<hotfish::tensor::Argument, 1> inputs{3.0f};
    program.run(*device, inputs, std::array{result.view()});
    const auto region = result.view().region();
    float value;
    region.buffer->getData(region.byteOffset, reinterpret_cast<char*>(&value), sizeof(value));
    return value == 6.0f ? 0 : 1;
}
