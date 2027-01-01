// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/canvas.hpp>
#include <hotfish/physics.hpp>
#include <hotfish/ray.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/shaders/fragment.hpp>
#include <hotfish/tensor.hpp>

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
void checkFabric(hotfish::Device& device) {
    using namespace hotfish;
    physics::Model model;
    const auto panel = geom::BSplineSurface::rectangle(1, 1, {1, 1}, {2, 2});
    physics::FabricMaterial cloth;
    cloth.warpBendingStiffness = .00035f;
    const auto body = model.addShell(panel, cloth);
    model.pinEdge(body, physics::PanelEdge::vMin);
    model.pinEdge(body, physics::PanelEdge::vMax, {.weight = .5f});
    auto world = model.compile(device, physics::AVBD{.iterations = 2});
    auto grid = world->sampleSurface(body, {4, 3});
    world->step(.01f);
    grid->update();
    const auto positions = grid->positions().view();
    if (positions.shape() != tensor::Shape{20, 3} || grid->triangles().size() != 24)
        throw std::runtime_error("Unexpected spline sampling layout");
    const auto region = positions.region();
    std::array<float, 60> xyz;
    region.buffer->getData(region.byteOffset, reinterpret_cast<char*>(xyz.data()), sizeof xyz);
    if (xyz[2] != 0 || !std::isfinite(xyz.back()) || xyz.back() >= 0)
        throw std::runtime_error("Expected a fixed edge and a yielding edge under gravity");
}

void checkMaterials() {
    using namespace hotfish::shader;
    ShaderGraph graph;
    Fragment fragment(graph);
    auto* material = graph.add<PhysicallyBasedMaterial>();
    auto tint = graph.k(hotfish::linalg::Vec3f(.8f, .3f, .1f));
    graph.frag(fragment.pbr(*material, {fragment.sheen(tint, graph.k(.5f), graph.k(.4f)),
                                        fragment.clearcoat(graph.k(.2f), graph.k(.3f), graph.k(1.5f))}));
    auto program = graph.compile(VertexParameters{VertexParameter::position(), VertexParameter::normal()});
    if (program.deferredPbr || program.stages.empty())
        throw std::runtime_error("Expected a specialized PBR shader");
    auto pipeline = PipelineConfiguration::builtIn();
    for (auto& stage : program.stages)
        if (stage.bind(pipeline).spirv().empty())
            throw std::runtime_error("Missing compiled material stage");
}
} // namespace

int main() {
    hotfish::scene::Scene scene;
    hotfish::canvas::Canvas canvas;
    canvas.add<hotfish::canvas::Text>().content = "${message}";
    if (canvas.bindingRequirements().size() != 1)
        return 1;

    checkMaterials();
    auto device = hotfish::Device::create(true, true);
    checkFabric(*device);
    using hotfish::scene::SensorChannel;
    hotfish::scene::SensorTarget sensor(*device, 8, 6, 2, {SensorChannel::depth, SensorChannel::objectId});
    if (sensor.tensor(SensorChannel::depth).view().shape() != hotfish::tensor::Shape{2, 6, 8}
        || sensor.tensor(SensorChannel::objectId).view().dtype() != hotfish::DType::int32)
        throw std::runtime_error("Invalid batched sensor outputs");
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
    const auto derivatives = hotfish::tensor::elementDerivatives(x * x, std::array{x});
    auto program = hotfish::tensor::compile(*device, std::array{x}, derivatives.gradient);
    hotfish::tensor::Tensor result(*device, {}, hotfish::BufferUsage{} | hotfish::BufferUsageFlag::Shared);
    const std::array<hotfish::tensor::Argument, 1> inputs{3.0f};
    program.run(*device, inputs, std::array{result.view()});
    const auto region = result.view().region();
    float value;
    region.buffer->getData(region.byteOffset, reinterpret_cast<char*>(&value), sizeof(value));
    return value == 6.0f ? 0 : 1;
}
