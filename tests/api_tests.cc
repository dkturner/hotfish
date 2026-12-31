// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/particles.hpp>
#include <hotfish/robot.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/rollout.hpp>
#include <hotfish/shader_kernel.hpp>
#include <hotfish/surface.hpp>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace hotfish;
using namespace hotfish::tensor;
using namespace hotfish::physics;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void set(Tensor& tensor, float x) {
    tensor.view().region().buffer->setData(0, reinterpret_cast<const char*>(&x), sizeof x);
}

float get(const Tensor& tensor, size_t index = 0) {
    float x;
    tensor.view().region().buffer->getData(index * sizeof x, reinterpret_cast<char*>(&x), sizeof x);
    return x;
}

void geometry() {
    auto panel = geom::BSplineSurface::rectangle(1, 1);
    auto field = surfaceWeights(panel, [](double u, double v) { return float((u + v) * .5); });
    auto basis = panel.basis(std::array<std::array<float, 2>, 2>{{{0, 0}, {.5f, .5f}}});
    auto samples = basis.apply<float>(field);
    check(samples.size() == 2 && samples[0] == 0 && std::abs(samples[1] - .5f) < 1e-6f, "Greville field");
    auto forces = basis.transposeApply<float>(samples);
    check(std::abs(std::inner_product(forces.begin(), forces.end(), field.begin(), 0.f) - .25f) < 1e-6f,
          "virtual work");
    check(std::abs(basis.du.apply<float>(field)[1] - .5f) < 1e-6f, "partial derivative");

    auto mesh = TetrahedralMesh::box({1, 1, 1});
    check(mesh.tetrahedra().size() == 48 && mesh.boundary().size() == 48, "oriented grid");
    auto ratios = mesh.volumeRatios(mesh.vertices());
    for (double ratio : ratios) check(std::abs(ratio - 1) < 1e-10, "rest volume");
    TetrahedralMesh::Point point{.12, .68, .45};
    auto e = mesh.embed(std::span(&point, 1));
    for (int axis = 0; axis < 3; axis++) {
        double value = 0;
        for (int j = 0; j < 4; j++) value += mesh.vertices()[e.indices[0][j]][axis] * e.weights[0][j];
        check(std::abs(value - point[axis]) < 1e-6, "embedded point");
    }
}

void elements(Device& device) {
    auto a = parameter("a"), b = parameter("b");
    auto local = elementDerivatives(a * a * b + 3 * b * b, std::array{a, b});
    auto x = input("x", {2});
    auto H = mapElements(std::array{a, b}, local.hessian, std::array{x, Expr(2)});
    auto program = compile(device, std::array{x}, H);
    std::array<float, 2> samples{2, -3};
    auto h = program.evaluate(std::array{HostArgument(std::span<const float>(samples))});
    check(h[0][1] == 4 && h[1][1] == -6 && h[2][0] == 6, "packed element Hessian");

    Model model;
    auto panel = geom::BSplineSurface::rectangle(1, 1, {1, 1}, {2, 2});
    FabricMaterial woven;
    woven.weftBendingStiffness = .003f;
    woven.warpCompressionStiffness = 400;
    auto coefficients = woven.coefficients();
    check(coefficients[7] == woven.bendingStiffness && coefficients[8] == .003f && coefficients[10] == 400 &&
              coefficients[11] == woven.weftStiffness,
          "directional fabric fallback");
    auto body = model.addShell(panel, woven);
    model.setFabricEnergy(
        body, [](const FabricStrain& s, const FabricCoefficients& m) { return .5f * m.warp * s.warp * s.warp; });
    model.pinEdge(body, PanelEdge::uMin);
    auto next = model.fabricStep(*model.initialState().deformable, .01f);
    Tensor positions(device, {9, 1, 3}, BufferUsageFlag::Shared);
    auto step = compile(device, {}, std::array{next.position});
    step.run(device, {}, std::array{positions.view()});
    auto world = model.compile(device, AVBD{.iterations = 1});
    world->setFabricMaterial(body, std::array{FabricMaterial{}});
    world->step(.01f);
    auto view = world->positions(body);
    std::array<float, 27> points;
    view.region().buffer->getData(view.region().byteOffset, reinterpret_cast<char*>(points.data()), sizeof(points));
    for (size_t i = 0; i < points.size(); ++i)
        check(std::abs(get(positions, i) - points[i]) < 1e-6f, "tensor/world positions");
}

void reverse(Device& device) {
    Tensor x(device, {1}, BufferUsageFlag::Shared), seed(device, {1}, BufferUsageFlag::Shared),
        dx(device, {1}, BufferUsageFlag::Shared);
    set(x, 2);
    set(seed, 1);
    auto sequence = [&] {
        StreamGraph graph(device), body(device);
        auto state = body.state(x.view());
        auto old = state.snapshot();
        state.update(old * old);
        graph.repeat(body, 2);
        return graph.compileVJP({x.view()}, {x.view()}, {seed.view()}, {dx.view()}, 2);
    }();
    sequence.run(device);
    check(get(x) == 16 && get(dx) == 32, "checkpointed VJP after graph destruction");

    auto initial = input("initial", {1}), action = input("action", {1}), parameter = input("gain", {1});
    Rollout rollout(device, {initial}, action, {initial + action * parameter}, {initial}, {parameter}, 2);
    Tensor y(device, {1}, BufferUsageFlag::Shared), dp(device, {1}, BufferUsageFlag::Shared);
    Tensor a(device, {1}), b(device, {1}), c(device, {1});
    set(x, 2);
    auto tape = rollout.forward({x.view()}, Views(3, seed.view()), {x.view()}, {y.view()}, {});
    rollout.backward(tape, {seed.view()}, std::vector<Seeds>(3, Seeds{seed.view()}), {dx.view()},
                     {a.view(), b.view(), c.view()}, {dp.view()});
    check(get(y) == 8 && get(dx) == 4 && get(dp) == 6, "rollout and parameter gradient");
}

void simulation(Device& device) {
    Particles p(device, {{0, 0, 0}, {.25f, 0, 0}, {.5f, 0, 0}}, 1, {}, 0, true);
    auto index = p.index(1.f, {}, 1);
    StreamGraph graph(device);
    auto query = index.query(graph);
    auto degree = query.sum([](ParticlePairs, const std::vector<Expr>&) { return Expr(1.f); });
    Tensor counts(device, {3}, BufferUsageFlag::Shared);
    graph.output(graph.input(degree->view()), counts.view());
    p.integrate(graph, Expr(1.f), .5f);
    graph.compile().run(device);
    check(get(counts) == 2 && get(p.positions) == .25f, "particle overflow and integration");
    Rods rods(device, {{0, 0, 0}, {0, 0, 1}, {0, 0, 2}});
    auto indexRods = rods.index(.1f);
    indexRods.bounds().run(device);
    rods.orientationSweep().run(device);
    auto x = input("x", {3, 3});
    auto block = inertiaBlock(x, full({3, 3}, 0));
    check(block.solve().shape() == x.shape(), "vertex block solve");
    auto robot = parseURDF(
        R"(<robot name="test"><link name="root"><collision><geometry><box size="1 1 1"/></geometry></collision></link></robot>)");
    Model model;
    model.addStatic(Plane{});
    auto imported = importURDF(model, std::move(robot));
    check(imported.links.at("root") == RigidBody(1) && imported.model == &model, "robot handle relocation");
    Tensor poses(device, {1, 2, 7});
    PoseCamera camera(device, poses.view(), imported.meshes, 8, 8);
    check(camera.labels().at("root") == 1 && camera.observations().view().shape() == Shape{1, 8, 8, 4},
          "camera layout");

    using scene::SensorChannel;
    scene::SensorTarget target(device, 7, 3, 2, {SensorChannel::depth, SensorChannel::objectId},
                               BufferUsageFlag::Shared, MSAA_4X, true);
    check(target.sampleCount() >= 1 && target.sampleCount() <= 4, "sensor sample count");
    auto& depth = target.tensor(SensorChannel::depth);
    check(depth.view().shape() == Shape{2, 3, 7} &&
          target.tensor(SensorChannel::objectId).view().dtype() == DType::int32, "sensor tensor layout");
    auto shader = Shader::compile(R"(#version 450
        layout(local_size_x=1) in;
        layout(r32f,binding=0) uniform image2D depth;
        void main() { imageStore(depth, ivec2(0), vec4(imageLoad(depth, ivec2(0)).r + 2)); }
    )", ShaderType::compute);
    auto* kernel = device.addComputePipeline(shader, 1, 0, 1);
    auto& image = target.image(SensorChannel::depth);
    const std::array bindings{ComputeBinding::storageImage(image, ComputeAccess::readWrite)};
    Tensor result(device, {3, 7}, BufferUsageFlag::Shared);
    DrawScope frame(&device);
    target.begin(*frame);
    target.record(*frame, 1);
    frame->dispatch({kernel, bindings});
    frame->copyToTensor(image, result.view());
    frame.submit()->wait();
    check(get(depth, 21) == 0, "empty sensor view must be clear");
    check(get(result) == 2, "storage image update after sensor resolve");
}

void visibility(Device& device) {
    const std::array<float, 12> spheres{0, 0, .5f, .1f, 2, 0, .5f, .1f, -1.25f, 0, .5f, .25f};
    BufferRegion input{device.allocateBuffer(sizeof(spheres)), 0, sizeof(spheres)};
    input.buffer->setData(spheres.begin(), spheres.end());
    InstanceCuller culler(device, 3, 16, true);
    DrawScope frame(&device);
    culler.recordIndexed(*frame, linalg::Mat4f::I(), input, input, {6, 3, 4, -2, 0});
    frame.submit()->wait();
    DrawIndexedIndirectCommand command;
    culler.arguments().getData(0, reinterpret_cast<char*>(&command), sizeof(command));
    check(command.indexCount == 6 && command.instanceCount == 2 && command.firstIndex == 4 &&
          command.vertexOffset == -2 && command.firstInstance == 0, "culled indexed command");
    std::array<uint32_t, 2> indices;
    culler.sourceIndices().getData(0, reinterpret_cast<char*>(indices.data()), sizeof(indices));
    check(indices[0] == 0 && indices[1] == 2, "sphere tangent to the left plane must survive");
}

void fragmentGraphs() {
    using namespace shader;
    ShaderGraph g;
    Fragment f(g);
    auto* m = g.add<PhysicallyBasedMaterial>();
    auto axis = g.k(linalg::Vec3f(1, 0, 0));
    auto tint = g.k(linalg::Vec3f(.7f, .3f, .2f));
    int calls = 0;
    auto custom = [&](PbrBuilder& p) {
        ++calls;
        p.diffuse = f.burley(p.baseColor, p.roughness, p.nv, p.light.cosine, p.vh);
        p.addEmission(tint * f.splat(g.k(1.f) - p.nv));
    };
    g.frag(f.pbr(*m, {custom, f.anisotropy(g.k(.6f), g.k(0.f), axis),
                      f.sheen(tint, g.k(.5f), g.k(.3f))}));
    auto inputs = VertexParameters{VertexParameter::position(), VertexParameter::normal()};
    auto first = g.compile(inputs);
    auto copy = ShaderGraph(g).compile(inputs);
    check(!first.deferredPbr && calls == 1 && first.hash() == copy.hash(), "modifier copies");
    auto dot = first.dotGraph();
    check(dot.find("hfBurley") != dot.npos && dot.find("hfCharlie") != dot.npos &&
          dot.find("D_GGX") == dot.npos, "specialised fragment graph");
    auto pipeline = PipelineConfiguration::builtIn();
    for (auto& stage : copy.stages) check(!stage.bind(pipeline).spirv().empty(), "PBR shader compilation");

    ShaderGraph customGraph;
    Fragment lib(customGraph);
    auto n = customGraph.k(linalg::Vec3f(0, 0, 1));
    auto rgb = lib.sumLights(n, [&](LightSample l) {
        return lib.lambert(n) * l.radiance * lib.splat(l.cosine * l.visibility);
    });
    customGraph.frag(lib.rgba(rgb, customGraph.k(1.f)));
    auto program = customGraph.compile(VertexParameter::position());
    for (auto& stage : program.stages) check(!stage.bind(pipeline).spirv().empty(), "custom shader compilation");
}

void kernel(Device& device) {
    using K = shader::ShaderKernel;
    auto k = K::compute({2, 1, 1});
    Tensor output(device, {2}, BufferUsageFlag::Shared);
    auto dest = k.storage(output.view(), ComputeAccess::write);
    auto xy = k.iterate({k.literal(1), k.literal(2)}, 3, [](K::Values v) { return K::Values{v[1], v[0]}; });
    auto i = k.invocation(0);
    auto pair = k.builtin("max", {k.builtin("vec2", xy), k.literal(0)});
    k.store(dest, i, k.select(k.binary("==", i, k.integer(0)), k.member(pair, "x"), k.member(pair, "y")));
    k.compile(device).run(device);
    check(get(output) == 2 && get(output, 1) == 1, "parallel shader assignment");
}
}  // namespace

int main() {
    try {
        geometry();
        fragmentGraphs();
        auto device = Device::create(true, true);
        elements(*device);
        reverse(*device);
        simulation(*device);
        visibility(*device);
        kernel(*device);
    } catch (const feature_not_available& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
