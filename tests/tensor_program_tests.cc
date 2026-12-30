// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/tensor.hpp>
#include <hotfish/physics.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <iostream>
#include <numeric>
#include <string_view>
#include <utility>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::tensor;

namespace {

using namespace boost::ut;

// Count the actual dispatches recorded through the public DrawContext interface.
struct DispatchCounter final : DrawContext {
    size_t count = 0;
    void dispatch(const ComputeDispatch&) override { ++count; }
    int swapchainIndex() const override { return -1; }
    Size2D framebufferSize() const override { return {}; }
    std::chrono::high_resolution_clock::time_point timestamp() const override { return {}; }
    void renderPass(RenderPass*) override {}
    void pipeline(Pipeline*) override {}
    void descriptorSet(set_t, DescriptorSet*) override {}
    void vertexBuffer(binding_t, Buffer*, size_t) override {}
    void vertexBuffers(binding_t, const BufferRegion*, size_t) override {}
    void indexBuffer(Buffer*, size_t, DType) override {}
    void pushConstants(const char*, size_t, size_t) override {}
    void primitiveTopology(PrimitiveTopology) override {}
    void drawVertices(uint32_t, uint32_t, uint32_t, uint32_t) override {}
    void drawIndices(uint32_t, uint32_t, uint32_t, int32_t, uint32_t) override {}
    void drawVerticesIndirect(BufferRegion, uint32_t, uint32_t, BufferRegion) override {}
    void drawIndicesIndirect(BufferRegion, uint32_t, uint32_t, BufferRegion) override {}
    void present() override {}
    void wait(Semaphore*, uint64_t) override {}
    void signal(Semaphore*, uint64_t) override {}
};

template <typename T>
void upload(const Tensor& tensor, std::span<const T> data) {
    tensor.view().region().buffer->setData(0, reinterpret_cast<const char*>(data.data()), data.size_bytes());
}

template <typename T>
std::vector<T> download(const Tensor& tensor) {
    auto region = tensor.view().region();
    std::vector<T> values(region.byteSize / sizeof(T));
    region.buffer->getData(region.byteOffset, reinterpret_cast<char*>(values.data()), region.byteSize);
    return values;
}

constexpr auto shared = BufferUsageFlag::Shared;

// Reduce every axis so a test loss is a scalar.
Expr total(Expr value) {
    while (!value.shape().empty())
        value = sum(value, 0);
    return value;
}

bool near(float actual, float expected, float tolerance = 1e-5f) {
    return std::abs(actual - expected) <= tolerance * std::max(1.f, std::abs(expected)) ||
           (std::isnan(actual) && std::isnan(expected));
}

bool allNear(std::span<const float> actual, std::span<const float> expected, float tolerance = 1e-5f) {
    return actual.size() == expected.size() &&
           std::ranges::equal(actual, expected, [&](float a, float b) { return near(a, b, tolerance); });
}

float halfToFloat(uint16_t half) {
    const uint32_t sign = uint32_t(half & 0x8000u) << 16, exponent = (half >> 10) & 0x1fu, mantissa = half & 0x3ffu;
    if (!exponent)
        return (sign ? -1.f : 1.f) * float(mantissa) * 5.9604644775390625e-8f;
    if (exponent == 31)
        return std::bit_cast<float>(sign | 0x7f800000u | mantissa << 13);
    return std::bit_cast<float>(sign | (exponent + 112) << 23 | mantissa << 13);
}

// Run a program with host-visible outputs shaped like its expressions and return them as floats.
std::vector<std::vector<float>> runFloat(Device& device, const Program& program, std::span<const Argument> inputs,
                                         std::span<const Expr> outputs) {
    std::vector<Tensor> results;
    std::vector<TensorView> views;
    for (const auto& output : outputs)
        views.push_back(results.emplace_back(device, output.shape(), shared, output.dtype()).view());
    program.run(device, inputs, views);
    std::vector<std::vector<float>> values;
    for (size_t i = 0; i < results.size(); ++i) {
        if (outputs[i].dtype() == DType::float16) {
            auto half = download<uint16_t>(results[i]);
            values.emplace_back(half.size());
            std::ranges::transform(half, values.back().begin(), halfToFloat);
        } else {
            values.push_back(download<float>(results[i]));
        }
    }
    return values;
}

void testAutodiff(Device& device) {
    "fixed scatter values and adjoints match the reference on strided irregular shapes"_test = [&] {
        const auto ids = tensor::constant({2, 5}, std::array<int32_t, 10>{2, 0, -1, 2, 4, 2, 0, 1, 9, 1});
        const auto width = dim("components");
        const auto edges = input("edges", {2, 5, width}), vertices = input("vertices", {5, width});
        const auto scattered = scatter_sum(ids, edges, 5);
        const auto scatterAdjoint = vjp(std::array{scattered}, std::array{edges}, std::array{vertices}).front();
        const auto gatherAdjoint = vjp(std::array{vertices[ids]}, std::array{vertices}, std::array{edges}).front();
        const auto forward = compile(device, std::array{edges}, std::array{scattered});
        const auto backward = compile(device, std::array{edges, vertices}, std::array{scatterAdjoint, gatherAdjoint});
        expect(forward.shaders().size() == 1_u);
        for (uint32_t n : {1u, 3u, 7u}) {
            Tensor backing(device, {20 * n}, shared), seeds(device, {5, n}, shared);
            Tensor rows(device, {5, n}, shared), sources(device, {2, 5, n}, shared);
            TensorView strided(backing.view().region(), {2, 5, n}, {10 * n, 2 * n, 2});
            std::vector<float> data(10 * n), interleaved(20 * n, -99.f), cotangents(5 * n);
            for (size_t i = 0; i < data.size(); ++i)
                interleaved[2 * i] = data[i] = .125f * float(i) - 2.f;
            std::iota(cotangents.begin(), cotangents.end(), -3.f);
            upload(backing, std::span<const float>(interleaved));
            upload(seeds, std::span<const float>(cotangents));
            forward.run(device, std::array<Argument, 1>{strided}, std::array{rows.view()});
            const auto values = forward.evaluate(std::array<HostArgument, 1>{std::span<const float>(data)});
            expect(allNear(download<float>(rows), values[0]));
            backward.run(device, std::array<Argument, 2>{strided, seeds.view()}, std::array{sources.view(), rows.view()});
            const auto gradients = backward.evaluate(std::array<HostArgument, 2>{
                std::span<const float>(data), std::span<const float>(cotangents)});
            expect(allNear(download<float>(sources), gradients[0]));
            expect(allNear(download<float>(rows), gradients[1]));
        }
    };

    "batched controller product and both adjoints match the reference"_test = [&] {
        const auto x = input("state", {2, 7, 5}), w = input("weights", {5, 3});
        const auto y = matmul(x, w), seed = input("seed", y.shape());
        const auto grads = vjp(std::array{y}, std::array{x, w}, std::array{seed});
        const std::array outputs{y, grads[0], grads[1]};
        const auto program = compile(device, std::array{x, w, seed}, outputs);
        Tensor xt(device, x.shape(), shared), wt(device, w.shape(), shared), st(device, seed.shape(), shared);
        auto values = [](Tensor& t) {
            std::vector<float> data(t.view().region().byteSize / sizeof(float));
            for (size_t i = 0; i < data.size(); ++i)
                data[i] = .125f * float(i % 11) - .75f;
            upload(t, std::span<const float>(data));
            return data;
        };
        const auto xs = values(xt), ws = values(wt), seeds = values(st);
        const auto cpu = program.evaluate(std::array<HostArgument, 3>{
            std::span<const float>(xs), std::span<const float>(ws), std::span<const float>(seeds)});
        const auto gpu = runFloat(device, program, std::array<Argument, 3>{xt.view(), wt.view(), st.view()}, outputs);
        for (size_t i = 0; i < cpu.size(); ++i)
            expect(allNear(gpu[i], cpu[i]));
    };

    "reverse mode handles shared inputs, repeated indices and broadcasting"_test = [&] {
        const auto x = input("x", {3, 2}), divisor = parameter("divisor"), unused = input("unused", {3});
        const auto rows = tensor::constant({4}, std::array<uint32_t, 4>{0, 0, 2, 8});
        const auto destinations = tensor::constant({3}, std::array<uint32_t, 3>{0, 0, 5});
        const std::array outputs{norm(gather(x, rows), 1), maximum(select(x, 1, 0) / divisor, 1.5f),
                                 scatter_sum(destinations, x, 2)};
        const std::array seeds{tensor::constant({4}, std::array{2.f, 3.f, 4.f, 7.f}),
                               tensor::constant({3}, std::array{4.f, 2.f, 1.f}),
                               tensor::constant({2, 2}, std::array{1.f, 2.f, 3.f, 4.f})};
        const std::array targets{x, divisor, unused};
        const auto gradients = vjp(outputs, targets, seeds);
        const auto program = compile(device, targets, gradients);
        const std::array values{3.f, 4.f, -5.f, 12.f, 0.f, 0.f};
        const std::array ignored{0.f, 1.f, 2.f};
        const auto cpu = program.evaluate(std::array<HostArgument, 3>{
            std::span<const float>(values), 2.f, std::span<const float>(ignored)});
        const auto close = [](float a, float b) { return std::abs(a - b) <= 1e-6f; };
        expect(std::ranges::equal(cpu[0], std::array{6.f, 6.f, 1.f, 2.f, 0.f, 0.f}, close));
        expect(std::ranges::equal(cpu[1], std::array{-3.f}));
        expect(std::ranges::equal(cpu[2], std::array{0.f, 0.f, 0.f}));

        constexpr auto shared = BufferUsageFlag::Shared;
        Tensor in(device, x.shape(), shared), extra(device, unused.shape(), shared);
        Tensor dx(device, x.shape(), shared), dp(device, divisor.shape(), shared), du(device, unused.shape(), shared);
        upload(in, std::span<const float>(values));
        upload(extra, std::span<const float>(ignored));
        program.run(device, std::array<Argument, 3>{in.view(), 2.f, extra.view()},
                    std::array{dx.view(), dp.view(), du.view()});
        expect(std::ranges::equal(download<float>(dx), cpu[0], close));
        expect(std::ranges::equal(download<float>(dp), cpu[1], close));
        expect(std::ranges::equal(download<float>(du), cpu[2], close));
        expect(throws<std::invalid_argument>([&] { grad(outputs[0], x); }));
        expect(throws<std::invalid_argument>([&] { vjp(outputs, targets, std::array{1.f * x}); }));
    };

    "reverse mode preserves the axis of a broadcast inserted dimension"_test = [&] {
        const auto weights = input("weights", {3});
        const auto data = tensor::constant({3, 2}, std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
        const auto loss = sum(sum(unsqueeze(weights, 1) * data, 1), 0);
        const auto program = compile(device, std::array{weights}, std::array{grad(loss, weights)});
        constexpr auto shared = BufferUsageFlag::Shared;
        const std::array values{.1f, .2f, .3f};
        Tensor in(device, weights.shape(), shared), out(device, weights.shape(), shared);
        upload(in, std::span<const float>(values));
        program.run(device, std::array<Argument, 1>{in.view()}, std::array{out.view()});
        expect(std::ranges::equal(download<float>(out), std::array{3.f, 7.f, 11.f}));
    };
}

void testJoints(Device& device) {
    "planar motor torque exchanges momentum and differentiates independently per environment"_test = [&] {
        physics::PlanarModel mechanism({0, 0});
        const auto a = mechanism.addParticle({-1, 0}, 1);
        const auto pivot = mechanism.addParticle({0, 0}, 1);
        const auto b = mechanism.addParticle({0, 1}, 1);
        const auto motor = mechanism.addMotor(mechanism.addHinge(a, pivot, b), 2);
        expect(motor == 0_u);

        const auto x = input("positions", {3, 2, 2}), v = input("velocities", {3, 2, 2});
        const auto u = input("commands", {1, 2});
        const auto next = mechanism.step(x, v, u, .01f);
        const auto loss = sum(select(select(next[1], 0, b), 1, 0), 0);
        const auto program = compile(device, std::array{x, v, u}, std::array{next[1], grad(loss, u)});
        constexpr auto shared = BufferUsageFlag::Shared;
        Tensor positions(device, x.shape(), shared), velocities(device, v.shape(), shared);
        Tensor actions(device, u.shape(), shared), result(device, v.shape(), shared), derivative(device, u.shape(), shared);
        const std::array initial{-1.f, 0.f, -1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f};
        const std::array<float, 12> stationary{};
        const std::array commands{.5f, -.5f};
        upload(positions, std::span<const float>(initial));
        upload(velocities, std::span<const float>(stationary));
        upload(actions, std::span<const float>(commands));
        program.run(device, std::array<Argument, 3>{positions.view(), velocities.view(), actions.view()},
                    std::array{result.view(), derivative.view()});
        const auto close = [](float a, float b) { return std::abs(a - b) < 1e-6f; };
        const std::array expected{0.f, .01f, 0.f, -.01f, .01f, -.01f, -.01f, .01f, -.01f, 0.f, .01f, 0.f};
        expect(std::ranges::equal(download<float>(result), expected, close));
        expect(std::ranges::equal(download<float>(derivative), std::array{-.02f, -.02f}, close));
    };

    "planar ground only applies normal force and friction at contacting particles"_test = [&] {
        physics::PlanarModel model({0, -9.81f}, 0, physics::PlanarGround{});
        model.addParticle({0, .05f}, 1, .05f);
        const auto x = input("positions", {1, 2, 2}), v = input("velocities", {1, 2, 2});
        const auto next = model.step(x, v, std::nullopt, .001f);
        const auto program = compile(device, std::array{x, v}, next);
        const std::array initial{0.f, .046f, 0.f, .2f};
        const std::array velocity{.3f, 0.f, .3f, 0.f};
        const auto result = program.evaluate(std::array<HostArgument, 2>{std::span<const float>(initial),
                                                                        std::span<const float>(velocity)});
        expect(result[1][0] < .3f && result[1][1] > 0.f);
        expect(result[1][2] == .3f && std::abs(result[1][3] + .00981f) < 1e-6f);
    };

    "rigid world joints enforce their axes, limit travel, and reset motor commands"_test = [&] {
        using namespace physics;
        Model mechanism({0, 0, -9.81f});
        const auto sliderBody = mechanism.addRigid(Sphere{.1f}, 1, {{2, 0, 1}});
        const auto hingeBody = mechanism.addRigid(Box{{.35f, .2f, .18f}}, 1, {{0, 0, 1}});
        const auto fixedBody = mechanism.addRigid(Sphere{.1f}, 1, {{4, 0, 1}});
        const auto slide = mechanism.addJoint(JointType::slider, std::nullopt, sliderBody, {2, 0, 1}, {1, 0, 0},
                                             std::array{-.12f, .12f});
        const auto hinge = mechanism.addJoint(JointType::hinge, std::nullopt, hingeBody, {0, 0, 1}, {0, 0, 1},
                                             std::array{-.3f, .3f});
        mechanism.addJoint(JointType::fixed, std::nullopt, fixedBody, {4, 0, 1});
        mechanism.addMotor(slide, 10);
        mechanism.addMotor(hinge, 1);
        auto world = mechanism.compile(device, {}, 2);
        world->setMotorCommands(std::array{1.f, 1.f});
        world->setMotorCommands(std::array{-1.f, -1.f}, 1);
        for (int i = 0; i < 180; ++i)
            world->step(1.f / 300, 2);

        const auto read = [](const TensorView& view, unsigned index = 0) {
            const auto storage = view.region();
            float value;
            storage.buffer->getData(storage.byteOffset + index * sizeof(float), reinterpret_cast<char*>(&value), sizeof(value));
            return value;
        };
        const float angle = read(world->jointState(hinge)), travel = read(world->jointState(slide));
        expect(angle > .2f && angle < .36f);
        expect(travel > .08f && travel < .16f);
        expect(read(world->jointState(hinge, 1)) < -.2f);
        expect(read(world->jointState(slide, 1)) < -.08f);
        expect(std::abs(read(world->pose(fixedBody), 2) - 1.f) < .01f);
        world->reset(std::array<uint32_t, 1>{0});
        for (int i = 0; i < 12; ++i)
            world->step(1.f / 300, 2);
        expect(std::abs(read(world->jointState(hinge))) < 1e-6f);
        expect(std::abs(read(world->jointState(slide))) < 1e-6f);
        expect(read(world->jointState(hinge, 1)) < -.2f);
    };
}

void testFriction(Device& device, bool sdf) {
    auto frictionTest = sdf ? "3D SDF friction matches finite differences"_test
                            : "3D plane friction matches finite differences"_test;
    frictionTest = [&] {
        using namespace physics;
        Model model({0, 0, 0});
        model.addRigid(Sphere{.2f}, 1, {{0, 0, .19f}}, {.8f});
        if (sdf) {
            const auto field = geom::SignedDistanceField::fromMesh(geom::PolygonMesh::cuboid(2, 2, .4f), .05f, .12f);
            model.addStatic(SDFCollider(field), {{0, 0, -.2f}}, {.8f});
        } else {
            model.addStatic(Plane{}, {}, {.8f});
        }
        const auto x = input("origin", {2, 1, 3});
        const auto q = input("orientation", {2, 1, 4});
        const auto v = input("velocity", {2, 1, 3});
        const auto w = input("spin", {2, 1, 3});
        const auto mu = parameter("friction_scale");
        const std::array inputs{x, q, v, w, mu};
        const auto motion = model.rigidStep(x, q, v, w, std::nullopt, .001f, {}, mu);
        const auto loss = select(select(select(motion[2], 0, 0), 0, 0), 0, 0);
        auto forward = compile(device, inputs, std::array{loss});
        auto backward = compile(device, inputs, std::array{grad(loss, mu), grad(loss, x)});

        std::array<float, 6> origins{.07f, .09f, .19f, 0, 0, sdf ? -.2f : 0.f};
        const std::array<float, 8> orientations{0, 0, 0, 1, 0, 0, 0, 1};
        const std::array<float, 6> velocities{1, .2f, 0, 0, 0, 0};
        const std::array<float, 6> spins{};
        const auto evaluate = [&](float friction) {
            return forward.evaluate(std::array<HostArgument, 5>{std::span<const float>(origins),
                std::span<const float>(orientations), std::span<const float>(velocities), std::span<const float>(spins), friction})[0][0];
        };
        const float muDerivative = (evaluate(1.002f) - evaluate(.998f)) / .004f;
        origins[2] += .0001f;
        const float above = evaluate(1);
        origins[2] -= .0002f;
        const float below = evaluate(1);
        origins[2] = .19f;
        const float heightDerivative = (above - below) / .0002f;

        constexpr auto shared = BufferUsageFlag::Shared;
        Tensor pBuf(device, x.shape(), shared), qBuf(device, q.shape(), shared);
        Tensor vBuf(device, v.shape(), shared), wBuf(device, w.shape(), shared);
        Tensor muGrad(device, {}, shared), xGrad(device, x.shape(), shared);
        upload(pBuf, std::span<const float>(origins));
        upload(qBuf, std::span<const float>(orientations));
        upload(vBuf, std::span<const float>(velocities));
        upload(wBuf, std::span<const float>(spins));
        backward.run(device, std::array<Argument, 5>{pBuf.view(), qBuf.view(), vBuf.view(), wBuf.view(), 1.f},
                     std::array{muGrad.view(), xGrad.view()});
        expect(muDerivative < -.008f && std::abs(download<float>(muGrad)[0] - muDerivative) < 4e-5f);
        expect(heightDerivative > 1.f && std::abs(download<float>(xGrad)[2] - heightDerivative) < .005f);
        origins[2] = .21f;
        expect(evaluate(1) == 1.f);
    };
}

void testExecution(Device& device) {
    "fused Euler program agrees with the CPU and accepts new bindings"_test = [&] {
        constexpr uint32_t n = 65;
        const Shape vectors{n, 3}, masses{n, 1};
        const auto x = input("position", vectors), v = input("velocity", vectors);
        const auto f = input("force", vectors), m = input("mass", masses);
        const auto dt = parameter("dt");
        const auto v1 = v + dt * f / m;
        auto program = compile(device, std::array{x, v, f, m, dt}, std::array{x + dt * v1, v1});
        expect(program.shaders().size() == 1_u);
        expect(program.workgroups()[0] == 4_u);
        expect(program.glsl().find("b4.data[i] =") != std::string::npos);
        expect(program.glsl().find("b5.data[i] =") != std::string::npos);

        constexpr auto hostVisible = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
        Tensor positions(device, vectors, hostVisible), velocity(device, vectors, hostVisible);
        Tensor force(device, vectors, hostVisible), nextPosition(device, vectors, hostVisible);
        Tensor nextVelocity(device, vectors, hostVisible), secondPosition(device, vectors, hostVisible);
        Tensor secondVelocity(device, vectors, hostVisible), mass(device, {n, 2}, hostVisible);

        // Keep every other element in the mass buffer to exercise a strided input.
        TensorView massView(mass.view().region(), masses, {2, 1});
        std::vector<float> hostX(n * 3), hostV(n * 3), hostF(n * 3), hostM(n), interleavedMass(n * 2);
        for (uint32_t i = 0; i < n; ++i) {
            hostM[i] = interleavedMass[i * 2] = float(1 + i % 4);
            for (uint32_t axis = 0; axis < 3; ++axis) {
                auto k = i * 3 + axis;
                hostX[k] = float(i) * 0.5f;
                hostV[k] = float(axis) - 1;
                hostF[k] = 2.0f;
            }
        }
        positions.view().region().buffer->setData(hostX.begin(), hostX.end());
        velocity.view().region().buffer->setData(hostV.begin(), hostV.end());
        mass.view().region().buffer->setData(interleavedMass.begin(), interleavedMass.end());

        auto shader = Shader::compile(R"glsl(#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) writeonly buffer Force { float data[]; } outputData;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < outputData.data.length()) outputData.data[i] = 2.0;
}
)glsl", ShaderType::compute);
        auto* pipeline = device.addComputePipeline(shader, 1);
        const std::array bindings{ComputeBinding{force.view().region(), ComputeAccess::write}};
        device.dispatch({pipeline, bindings, {}, program.workgroups()});

        const auto close = [](float a, float b) { return std::abs(a - b) <= 2e-5f; };
        auto check = [&](const Tensor& x0, const Tensor& v0, float step,
                         const Tensor& x1, const Tensor& v1) {
            const std::array<Argument, 5> inputs{x0.view(), v0.view(), force.view(), massView, step};
            const std::array outputs{x1.view(), v1.view()};
            const std::array<HostArgument, 5> referenceInputs{
                std::span<const float>(hostX), std::span<const float>(hostV),
                std::span<const float>(hostF), std::span<const float>(hostM), step};
            const auto reference = program.evaluate(referenceInputs);
            program.run(device, inputs, outputs);
            std::vector<float> actualX(n * 3), actualV(n * 3);
            x1.view().region().buffer->getData(0, reinterpret_cast<char*>(actualX.data()), actualX.size() * sizeof(float));
            v1.view().region().buffer->getData(0, reinterpret_cast<char*>(actualV.data()), actualV.size() * sizeof(float));
            expect(std::ranges::equal(actualX, reference[0], close));
            expect(std::ranges::equal(actualV, reference[1], close));
            for (size_t i = 0; i < actualX.size(); ++i) {
                const auto expectedV = hostV[i] + step * hostF[i] / hostM[i / 3];
                expect(close(actualV[i], expectedV) && close(actualX[i], hostX[i] + step * expectedV));
            }
            hostX = std::move(actualX);
            hostV = std::move(actualV);
        };
        check(positions, velocity, 0.25f, nextPosition, nextVelocity);
        check(nextPosition, nextVelocity, 0.5f, secondPosition, secondVelocity);
        expect(throws<std::invalid_argument>([&] {
            const std::array<Argument, 5> inputs{positions.view(), velocity.view(), force.view(), massView, 0.25f};
            program.run(device, inputs, std::array{positions.view(), nextVelocity.view()});
        }));
    };

    "gather and axis reductions preserve dtype, order and bounds"_test = [&] {
        constexpr auto visible = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
        const std::array<uint32_t, 6> packedIndices{2, 0, 1, 4, 3, 1};
        const std::array<uint32_t, 9> paddedIndices{2, 0, 99, 1, 4, 99, 3, 1, 99};
        const std::array<float, 8> samples{3, 4, 0, 0, -8, 6, 5, -12};
        const std::array<uint32_t, 4> flags{16777217, 16777219, 16777221, 16777223};

        const auto x = input("samples", {4, 2});
        const auto i = input("indices", {3, 2}, DType::uint32);
        const auto tags = input("flags", {4}, DType::uint32);
        const auto selected = select(i, 1, 1);
        const auto gathered = x[i];
        auto program = compile(device, std::array{x, i, tags},
                               std::array{gathered, norm(gathered, 2), sum(x, 0), tags[selected]});
        const std::array expectedGather{ -8.f, 6.f, 3.f, 4.f, 0.f, 0.f, 0.f, 0.f, 5.f, -12.f, 0.f, 0.f };
        const std::array expectedNorm{10.f, 5.f, 0.f, 0.f, 13.f, 0.f};
        const std::array expectedSum{0.f, -2.f};
        const std::array<uint32_t, 3> expectedFlags{flags[0], 0, flags[1]};
        const std::array<HostArgument, 3> host{std::span<const float>(samples),
            std::span<const uint32_t>(packedIndices), std::span<const uint32_t>(flags)};
        auto reference = program.evaluateTyped(host);
        expect(std::ranges::equal(std::get<std::vector<float>>(reference[0]), expectedGather));
        expect(std::ranges::equal(std::get<std::vector<float>>(reference[1]), expectedNorm));
        expect(std::ranges::equal(std::get<std::vector<float>>(reference[2]), expectedSum));
        expect(std::ranges::equal(std::get<std::vector<uint32_t>>(reference[3]), expectedFlags));

        Tensor samplesBuffer(device, {4, 2}, visible);
        Tensor indexBuffer(device, {3, 3}, visible, DType::uint32);
        Tensor flagBuffer(device, {4}, visible, DType::uint32);
        upload(samplesBuffer, std::span<const float>(samples));
        upload(indexBuffer, std::span<const uint32_t>(paddedIndices));
        upload(flagBuffer, std::span<const uint32_t>(flags));
        TensorView stridedIndices(indexBuffer.view().region(), {3, 2}, {3, 1}, DType::uint32);
        Tensor readback(device, {3, 2, 2}, visible), lengths(device, {3, 2}, visible);
        Tensor totals(device, {2}, visible), gatheredFlags(device, {3}, visible, DType::uint32);
        const std::array<Argument, 3> args{samplesBuffer.view(), stridedIndices, flagBuffer.view()};
        program.run(device, args, std::array{readback.view(), lengths.view(), totals.view(), gatheredFlags.view()});
        expect(std::ranges::equal(download<float>(readback), expectedGather));
        expect(allNear(download<float>(lengths), expectedNorm));
        expect(std::ranges::equal(download<float>(totals), expectedSum));
        expect(std::ranges::equal(download<uint32_t>(gatheredFlags), expectedFlags));
        expect(throws<std::invalid_argument>([&] { gather(x, x); }));
        expect(throws<std::invalid_argument>([&] { norm(gathered, 3); }));
        expect(throws<std::invalid_argument>([&] { scatter_sum(i, x, 4); }));
        expect(throws<std::invalid_argument>([&] {
            auto wrongType = TensorView(indexBuffer.view().region(), {3, 2}, {3, 1});
            program.run(device, std::array<Argument, 3>{samplesBuffer.view(), wrongType, flagBuffer.view()},
                        std::array{readback.view(), lengths.view(), totals.view(), gatheredFlags.view()});
        }));
    };

    "sequences ordered programs over reusable state and rejects external access conflicts"_test = [&] {
        constexpr auto visible = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
        Tensor state(device, {3}, visible), temporary(device, {3});
        const std::array initial{1.f, 2.f, 3.f};
        upload(state, std::span<const float>(initial));

        Sequence advance;
        const auto x = input("state", {3});
        {
            const auto delta = parameter("delta");
            auto increment = compile(device, std::array{x, delta}, std::array{x + delta});
            auto doubleValue = compile(device, std::array{x}, std::array{x * 2.f});
            expect(throws<std::invalid_argument>([&] {
                advance.append(doubleValue, std::array<Argument, 1>{state.view()}, std::array{state.view()});
            }));
            advance.append(increment, std::array<Argument, 2>{state.view(), 1.f}, std::array{temporary.view()});
            advance.append(doubleValue, std::array<Argument, 1>{temporary.view()}, std::array{state.view()});
        }
        advance.run(device, 0);
        expect(std::ranges::equal(download<float>(state), initial));
        advance.run(device, 3);
        expect(std::ranges::equal(download<float>(state), std::array{22.f, 30.f, 38.f}));

        auto memory = state.beginExternalAccess();
        expect(memory.cudaDevice == -1);
        auto numbers = std::span(static_cast<float*>(memory.data), 3);
        expect(std::ranges::equal(numbers, std::array{22.f, 30.f, 38.f}));
        expect(throws<std::logic_error>([&] { advance.run(device); }));
        expect(throws<std::logic_error>([&] { state.beginExternalAccess(); }));
        expect(throws<std::logic_error>([&] { download<float>(state); }));
        numbers[0] = 0;
        state.endExternalAccess();
        advance.run(device);
        expect(std::ranges::equal(download<float>(state), std::array{2.f, 62.f, 78.f}));

        Sequence expired;
        auto copy = compile(device, std::array{x}, std::array{x});
        {
            Tensor shortLived(device, {3});
            expired.append(copy, std::array<Argument, 1>{state.view()}, std::array{shortLived.view()});
        }
        expect(throws<std::logic_error>([&] { expired.run(device); }));
    };

    "indexed spring forces feed Euler through a GPU buffer"_test = [&] {
        constexpr uint32_t particles = 5, springs = 129;
        constexpr float stiffness = 0.25f, rest = 1.f, dt = 0.125f, epsilon = 1e-6f;
        constexpr auto visible = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
        const Shape coordinates{particles, 3};
        const std::array<float, particles * 3> positions{0, 0, 0, 3, 0, 0, 3, 4, 0, 0, 4, 0, 0, 0, 2};
        const std::array<float, particles * 3> velocities{};
        std::array<uint32_t, springs * 2> edges{};
        for (uint32_t i = 0; i < springs; ++i) {
            edges[2 * i] = i % 4;
            edges[2 * i + 1] = (i + 1) % 4;
        }
        edges[1] = edges[0]; // A zero-length spring gives zero force.

        const auto x = input("position", coordinates);
        const auto e = input("edges", {springs, 2}, DType::uint32);
        const auto a = select(e, 1, 0), b = select(e, 1, 1);
        const auto d = x[b] - x[a];
        const auto length = norm(d, 1);
        const auto contribution = unsqueeze(stiffness * (length - rest), 1) * d
                                  / maximum(unsqueeze(length, 1), epsilon);
        const auto force = scatter_sum(a, contribution, particles) - scatter_sum(b, contribution, particles);
        auto springProgram = compile(device, std::array{x, e}, std::array{force});
        expect(springProgram.shaders().size() > 1_u);

        const auto velocity = input("velocity", coordinates), forceInput = input("force", coordinates);
        const auto step = parameter("dt");
        const auto nextVelocity = velocity + step * forceInput;
        auto euler = compile(device, std::array{x, velocity, forceInput, step},
                             std::array{x + step * nextVelocity, nextVelocity});
        Tensor xGpu(device, coordinates), vGpu(device, coordinates);
        Tensor edgesGpu(device, {springs, 2}, {}, DType::uint32);
        Tensor forcesGpu(device, coordinates, visible);
        Tensor nextXGpu(device, coordinates, visible), nextVGpu(device, coordinates, visible);
        upload(xGpu, std::span<const float>(positions));
        upload(vGpu, std::span<const float>(velocities));

        auto verifyStep = [&] {
            upload(edgesGpu, std::span<const uint32_t>(edges));
            const auto cpu = springProgram.evaluate(std::array<HostArgument, 2>{
                std::span<const float>(positions), std::span<const uint32_t>(edges)});
            std::array<float, particles * 3> expected{};
            for (uint32_t i = 0; i < springs; ++i) {
                auto from = edges[2 * i], to = edges[2 * i + 1];
                const auto component = [&](uint32_t particle, uint32_t axis) {
                    return particle < particles ? positions[3 * particle + axis] : 0.f;
                };
                std::array<float, 3> delta{};
                for (uint32_t axis = 0; axis < 3; ++axis)
                    delta[axis] = component(to, axis) - component(from, axis);
                auto len = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    auto f = stiffness * (len - rest) * delta[axis] / std::max(epsilon, len);
                    if (from < particles)
                        expected[3 * from + axis] += f;
                    if (to < particles)
                        expected[3 * to + axis] -= f;
                }
            }
            const auto close = [](float lhs, float rhs) { return std::abs(lhs - rhs) < 1e-4f; };
            expect(std::ranges::equal(cpu[0], expected, close));

            springProgram.run(device, std::array<Argument, 2>{xGpu.view(), edgesGpu.view()},
                              std::array{forcesGpu.view()});
            euler.run(device, std::array<Argument, 4>{xGpu.view(), vGpu.view(), forcesGpu.view(), dt},
                      std::array{nextXGpu.view(), nextVGpu.view()});
            expect(std::ranges::equal(download<float>(forcesGpu), expected, close));
            const auto nextX = download<float>(nextXGpu), nextV = download<float>(nextVGpu);
            for (size_t i = 0; i < expected.size(); ++i) {
                expect(close(nextV[i], dt * expected[i]));
                expect(close(nextX[i], positions[i] + dt * nextV[i]));
            }
        };
        verifyStep();
        edges.fill(particles); // Reusing the compiled program clears every accumulator and skips invalid destinations.
        verifyStep();
        edges[0] = 1; // A valid destination can still receive a contribution from a guarded gather.
        verifyStep();
    };
}

void testMath(Device& device) {
    "bounded sums skip padding and propagate gradients only through the valid prefix"_test = [&] {
        const auto lengths = tensor::constant({3}, std::array<uint32_t, 3>{0, 2, UINT32_MAX});
        for (uint32_t width : {4u, 1025u}) {
            const auto x = input("x", {3, width, 3});
            const auto y = sum_valid(x, 1, lengths);
            const auto forward = compile(device, std::array{x}, std::array{y});
            Tensor data(device, x.shape(), shared);
            std::vector<float> packed(9 * width, 1.f), expected(9 * width, 0.f);
            for (size_t i = 0; i < packed.size(); ++i) {
                if ((i >= 3 * width && i < 3 * width + 6) || i >= 6 * width)
                    expected[i] = 1.f;
                else
                    packed[i] = std::numeric_limits<float>::quiet_NaN();
            }
            upload(data, std::span<const float>(packed));
            const std::array<Argument, 1> args{data.view()};
            const auto gpu = runFloat(device, forward, args, std::array{y});
            const auto cpu = forward.evaluate(std::array<HostArgument, 1>{std::span<const float>(packed)});
            expect(allNear(gpu[0], cpu[0]));
            expect(allNear(gpu[0], std::array<float, 9>{0, 0, 0, 2, 2, 2, float(width), float(width), float(width)}));
            const auto g = grad(total(y), x);
            const auto backward = compile(device, std::array{x}, std::array{g});
            expect(allNear(runFloat(device, backward, args, std::array{g})[0], expected));
            expect(throws<std::invalid_argument>([&] { sum_valid(x, 0, lengths); }));
            expect(throws<std::invalid_argument>([&] { sum_valid(x, 1, cast(lengths, DType::float32)); }));
        }
    };

    "blocked reductions handle strided inputs, odd tails and fused consumers"_test = [&] {
        constexpr uint32_t width = 1025;
        const Shape shape{2, width, 3};
        const auto x = input("rows", shape);
        const std::array outputs{sum(x, 1) + 2.f, mean(x, 1), norm(x, 1), amin(x, 1), amax(x, 1)};
        const auto program = compile(device, std::array{x}, outputs);
        Tensor backing(device, {2, width, 6}, shared);
        TensorView view(backing.view().region(), shape, {width * 6, 6, 2});
        std::vector<float> packed(2 * width * 3), padded(2 * packed.size(), -1000.f);
        for (size_t i = 0; i < packed.size(); ++i)
            padded[2 * i] = packed[i] = float(int(i % 37) - 18) * .125f;
        padded[2] = packed[1] = std::numeric_limits<float>::quiet_NaN();
        // Put the extremes in the final, one-element block.
        padded[2 * (width - 1) * 3] = packed[(width - 1) * 3] = 32.f;
        padded[2 * (packed.size() - 1)] = packed.back() = -32.f;
        upload(backing, std::span<const float>(padded));
        const auto gpu = runFloat(device, program, std::array<Argument, 1>{view}, outputs);
        const auto cpu = program.evaluate(std::array<HostArgument, 1>{std::span<const float>(packed)});
        for (size_t i = 0; i < outputs.size(); ++i)
            expect(allNear(gpu[i], cpu[i])) << "strided reduction" << i;
    };

    "long reductions combine full-width partials and apply the final operation once"_test = [&] {
        constexpr uint32_t count = 65537;
        const auto x = input("values", {count});
        const auto half = cast(x, DType::float16);
        // Widen the outputs so the test does not require narrow storage support.
        const std::array outputs{cast(mean(half, 0), DType::float32), cast(norm(half, 0), DType::float32),
                                 cast(sum(cast(x, DType::uint8), 0), DType::float32)};
        const auto program = compile(device, std::array{x}, outputs);
        expect(program.shaders().size() > 1_u);
        std::vector<float> data(count, 2000.f);
        data.back() = 1.f;
        Tensor values(device, x.shape(), shared);
        upload(values, std::span<const float>(data));
        const auto gpu = runFloat(device, program, std::array<Argument, 1>{values.view()}, outputs);
        expect(near(gpu[0][0], float((65536.0 * 2000 + 1) / count)));
        expect(near(gpu[1][0], float(std::sqrt(65536.0 * 2000 * 2000 + 1))));
        expect(gpu[2][0] == 1.f);
    };

    "elementwise math, choices and reductions agree with the CPU reference"_test = [&] {
        const auto x = input("x", {4, 3});
        const std::array<float, 12> data{.5f, -1.25f, 2.f, 3.f, -.75f, .1f, 1.5f, -2.f, 0.f, 4.f, .25f, -3.f};
        const auto positive = abs(x) + .5f;
        const std::array outputs{
            exp(x * .5f), tensor::log(positive), sin(x), cos(x), tanh(x * 4.f), abs(x), -x, pow(x, 2.f),
            pow(positive, .5f * x), pow(x, 3.f), where(less(x, 0.f), x * 3.f, x), minimum(x, .25f),
            mean(x, 0), amax(x, 1), amin(x, 0), equal(x, 0.f), greater(x, 1.f),
        };
        const auto program = compile(device, std::array{x}, outputs);
        const auto cpu = program.evaluate(std::array<HostArgument, 1>{std::span<const float>(data)});
        for (size_t i = 0; i < data.size(); ++i) {
            const auto v = data[i];
            expect(near(cpu[0][i], std::exp(v * .5f)) && near(cpu[1][i], std::log(std::abs(v) + .5f)));
            expect(near(cpu[7][i], v * v) && near(cpu[9][i], v * v * v));
            expect(cpu[10][i] == (v < 0 ? v * 3 : v) && cpu[11][i] == std::min(v, .25f));
        }
        expect(allNear(cpu[12], std::array{(.5f + 3.f + 1.5f + 4.f) / 4, (-1.25f - .75f - 2.f + .25f) / 4,
                                           (2.f + .1f + 0.f - 3.f) / 4}));
        expect(std::ranges::equal(cpu[13], std::array{2.f, 3.f, 1.5f, 4.f}));
        expect(std::ranges::equal(cpu[14], std::array{.5f, -2.f, -3.f}));

        Tensor in(device, x.shape(), shared);
        upload(in, std::span<const float>(data));
        const auto gpu = runFloat(device, program, std::array<Argument, 1>{in.view()}, outputs);
        for (size_t k = 0; k < outputs.size(); ++k)
            expect(allNear(gpu[k], cpu[k], 2e-5f)) << "output" << k;
        expect(throws<std::invalid_argument>([&] { exp(input("i", {2}, DType::int32)); }));
        expect(throws<std::invalid_argument>([&] { mean(input("u", {2}, DType::uint32), 0); }));
    };

    "new operations differentiate like finite differences"_test = [&] {
        const auto x = input("x", {2, 3}), w = input("w", {3, 2});
        const auto loss = total(matmul(tanh(x), w) * matmul(tanh(x), w)) + total(einsum("ij,jk->ik", sin(x), cos(w))) +
            total(transpose(reshape(x, {3, 2}), 0, 1) * exp(transpose(w, 0, 1) * .2f)) +
            total(where(less(x, .2f), tensor::log(abs(x) + 1.f), pow(abs(x) + .5f, transpose(w, 0, 1)))) +
            total(mean(x, 1) * amax(x, 1)) + total(amin(w, 1)) + total(minimum(x, .1f)) +
            total(permute(x, std::array<uint32_t, 2>{1, 0}) * w) + total(-abs(w)) +
            total(einsum("...i,...i->...", x, x));
        const auto gradients = vjp(std::array{loss}, std::array{x, w}, std::array{Expr(1.f)});
        const auto forward = compile(device, std::array{x, w}, std::array{loss});
        const auto backward = compile(device, std::array{x, w}, gradients);
        std::array<float, 6> xs{.3f, -.7f, 1.1f, -1.4f, .9f, .05f}, ws{.4f, -.6f, .8f, .25f, -1.2f, .7f};
        const auto evaluate = [&] {
            return forward.evaluate(std::array<HostArgument, 2>{std::span<const float>(xs), std::span<const float>(ws)})[0][0];
        };
        const auto analytic = backward.evaluate(std::array<HostArgument, 2>{std::span<const float>(xs),
                                                                          std::span<const float>(ws)});
        for (auto [values, gradient] : {std::pair{&xs, &analytic[0]}, std::pair{&ws, &analytic[1]}}) {
            for (size_t i = 0; i < values->size(); ++i) {
                constexpr float h = 1e-2f;
                const auto original = (*values)[i];
                (*values)[i] = original + h;
                const auto up = evaluate();
                (*values)[i] = original - h;
                const auto down = evaluate();
                (*values)[i] = original;
                expect(near((*gradient)[i], (up - down) / (2 * h), 2e-2f)) << i << (*gradient)[i] << (up - down) / (2 * h);
            }
        }
        Tensor xt(device, x.shape(), shared), wt(device, w.shape(), shared);
        upload(xt, std::span<const float>(xs));
        upload(wt, std::span<const float>(ws));
        const auto gpu = runFloat(device, backward, std::array<Argument, 2>{xt.view(), wt.view()}, gradients);
        expect(allNear(gpu[0], analytic[0], 1e-4f) && allNear(gpu[1], analytic[1], 1e-4f));
    };
}

void testShapes(Device& device) {
    "concat preserves middle-axis ordering and accumulates adjoints for repeated parts"_test = [&] {
        const auto x = input("x", {2, 1, 2}), y = input("y", {2, 2, 2});
        const auto joined = concat(std::array{x, y, x}, -2);
        expect(joined.shape() == Shape{2, 4, 2});
        std::array<float, 16> weights;
        std::iota(weights.begin(), weights.end(), 1.f);
        const auto seed = input("seed", joined.shape());
        const auto derivatives = vjp(std::array{joined}, std::array{x, y}, std::array{seed});
        const auto rejoined = vjp(derivatives, std::array{seed}, std::array{x, y}).front();
        const std::array outputs{joined, derivatives[0], derivatives[1], rejoined};
        const auto program = compile(device, std::array{x, y, seed}, outputs);
        const std::array xs{1.f, 2.f, 3.f, 4.f};
        const std::array ys{5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f};
        const auto cpu = program.evaluate(std::array<HostArgument, 3>{std::span<const float>(xs),
                                                                     std::span<const float>(ys),
                                                                     std::span<const float>(weights)});
        expect(std::ranges::equal(cpu[0], std::array{1.f, 2.f, 5.f, 6.f, 7.f, 8.f, 1.f, 2.f,
                                                    3.f, 4.f, 9.f, 10.f, 11.f, 12.f, 3.f, 4.f}));
        expect(std::ranges::equal(cpu[1], std::array{8.f, 10.f, 24.f, 26.f}));
        expect(std::ranges::equal(cpu[2], std::array{3.f, 4.f, 5.f, 6.f, 11.f, 12.f, 13.f, 14.f}));
        expect(cpu[3] == cpu[0]);

        const std::array padded{1.f, 2.f, -1.f, 3.f, 4.f, -1.f};
        Tensor xt(device, {2, 3}, shared), yt(device, y.shape(), shared), wt(device, seed.shape(), shared);
        upload(xt, std::span<const float>(padded));
        upload(yt, std::span<const float>(ys));
        upload(wt, std::span<const float>(weights));
        TensorView strided(xt.view().region(), x.shape(), {3, 2, 1});
        const auto gpu = runFloat(device, program, std::array<Argument, 3>{strided, yt.view(), wt.view()}, outputs);
        expect(gpu == cpu);
    };

    "reshape, permute, matmul and einsum match explicit loops"_test = [&] {
        const auto a = input("a", {2, 3, 4}), b = input("b", {4, 5}), v = input("v", {4});
        std::vector<float> as(24), bs(20), vs{1.f, -2.f, .5f, 3.f};
        std::iota(as.begin(), as.end(), -6.f);
        for (size_t i = 0; i < bs.size(); ++i)
            bs[i] = float(i % 7) * .25f - .5f;
        const std::array outputs{
            matmul(a, b), matmul(a, v), matmul(v, b), einsum("bij,jk->bik", a, b), einsum("bij->jb", a),
            einsum("bij,j,jk", a, v, b), permute(a, std::array<uint32_t, 3>{2, 0, 1}), reshape(a, {6, 4}),
            einsum("ij,ij->", reshape(a, {6, 4}), reshape(a, {6, 4})), matmul(unsqueeze(b, 0), transpose(b, 0, 1)),
        };
        const auto program = compile(device, std::array{a, b, v}, outputs);
        const std::array<HostArgument, 3> host{std::span<const float>(as), std::span<const float>(bs),
                                               std::span<const float>(vs)};
        const auto cpu = program.evaluate(host);
        const auto A = [&](int i, int j, int k) { return as[i * 12 + j * 4 + k]; };
        const auto B = [&](int j, int k) { return bs[j * 5 + k]; };
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 5; ++k) {
                    float dot = 0, weighted = 0;
                    for (int m = 0; m < 4; ++m) {
                        dot += A(i, j, m) * B(m, k);
                        weighted += A(i, j, m) * vs[m] * B(m, k);
                    }
                    expect(near(cpu[0][(i * 3 + j) * 5 + k], dot) && near(cpu[3][(i * 3 + j) * 5 + k], dot));
                    expect(near(cpu[5][(i * 3 + j) * 5 + k], weighted));
                }
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 3; ++j) {
                float dot = 0;
                for (int m = 0; m < 4; ++m)
                    dot += A(i, j, m) * vs[m];
                expect(near(cpu[1][i * 3 + j], dot));
                for (int m = 0; m < 4; ++m)
                    expect(cpu[6][(m * 2 + i) * 3 + j] == A(i, j, m));
            }
        for (int i = 0; i < 2; ++i)
            for (int m = 0; m < 4; ++m)
                expect(near(cpu[4][m * 2 + i], A(i, 0, m) + A(i, 1, m) + A(i, 2, m)));
        expect(outputs[2].shape() == Shape{5} && outputs[8].shape().empty() && outputs[9].shape() == Shape{1, 4, 4});
        expect(std::ranges::equal(cpu[7], as));
        expect(near(cpu[8][0], std::inner_product(as.begin(), as.end(), as.begin(), 0.f)));

        Tensor at(device, a.shape(), shared), bt(device, b.shape(), shared), vt(device, v.shape(), shared);
        upload(at, std::span<const float>(as));
        upload(bt, std::span<const float>(bs));
        upload(vt, std::span<const float>(vs));
        const auto gpu = runFloat(device, program, std::array<Argument, 3>{at.view(), bt.view(), vt.view()}, outputs);
        for (size_t k = 0; k < outputs.size(); ++k)
            expect(allNear(gpu[k], cpu[k], 1e-5f)) << "output" << k;
        expect(throws<std::invalid_argument>([&] { matmul(a, a); }));
        expect(throws<std::invalid_argument>([&] { einsum("ii->i", std::array{reshape(b, {2, 10})}); }));
        expect(throws<std::invalid_argument>([&] { einsum("ij->k", std::array{b}); }));
        expect(throws<std::invalid_argument>([&] { reshape(a, {5, 5}); }));
        expect(throws<std::invalid_argument>([&] { permute(a, std::array<uint32_t, 3>{0, 0, 1}); }));
    };

    "a stacked output stores each row from one invocation that shares its components' work"_test = [&] {
        constexpr uint32_t rows = 300;
        const auto x = input("x", {rows});
        const auto shared = sin(x) * x;
        const auto program = compile(device, std::array{x}, std::array{stack(std::vector<Expr>{
                                                                shared * 2.f, shared + 1.f, cos(x)})});
        expect(program.shaders().size() == 1_u);
        expect(program.workgroups()[0] == (rows + 63) / 64);
        const auto& glsl = program.glsl();
        expect(glsl.find("sin(") != std::string::npos && glsl.find("sin(") == glsl.rfind("sin("));
        std::vector<float> values(rows);
        for (uint32_t i = 0; i < rows; ++i)
            values[i] = float(i) * .03f - 4.f;
        Tensor in(device, {rows}, BufferUsageFlag::Shared), out(device, {rows, 3}, BufferUsageFlag::Shared);
        upload(in, std::span<const float>(values));
        program.run(device, std::array<Argument, 1>{in.view()}, std::array{out.view()});
        const auto result = download<float>(out);
        bool matches = true;
        for (uint32_t i = 0; i < rows; ++i) {
            const float v = values[i], s = std::sin(v) * v;
            matches = matches && near(result[3 * i], s * 2, 1e-4f) && near(result[3 * i + 1], s + 1, 1e-4f) &&
                      near(result[3 * i + 2], std::cos(v), 1e-4f);
        }
        expect(matches);
    };

    "programs over more than four million elements use a two-dimensional grid"_test = [&] {
        constexpr uint32_t count = 5'000'000;
        const auto x = input("x", {count}, DType::uint32);
        const auto program = compile(device, std::array{x}, std::array{x * 3.f + 1.f});
        expect(program.workgroups() == std::array<uint32_t, 3>{65535, 2, 1});
        std::vector<uint32_t> values(count);
        std::iota(values.begin(), values.end(), 0u);
        Tensor in(device, {count}, shared, DType::uint32), out(device, {count}, shared, DType::uint32);
        upload(in, std::span<const uint32_t>(values));
        program.run(device, std::array<Argument, 1>{in.view()}, std::array{out.view()});
        const auto result = download<uint32_t>(out);
        bool exact = true;
        for (uint32_t i = 0; i < count; ++i)
            exact = exact && result[i] == 3 * i + 1;
        expect(exact);
    };
}

void testTypes(Device& device) {
    "int32 arithmetic, casts and integer reductions are exact"_test = [&] {
        const auto i = input("i", {5}, DType::int32), u = input("u", {5}, DType::uint32);
        const auto table = tensor::constant({3}, std::array{10.f, 20.f, 30.f});
        const std::array outputs{
            i * 3.f + 1.f, i / 2.f, -i, abs(i), cast(cast(i, DType::float32) * 1.5f, DType::int32),
            where(i, u, u * 2.f), cast(u, DType::int32), scatter_sum(u, i, 4), full({2}, -7, DType::int32),
            i / tensor::constant({5}, std::array<int32_t, 5>{0, -1, 2, 3, -2}),
            scatter_min(u, i, 4), scatter_max(u, i, 4), scatter_min(u, u, 4), scatter_max(u, u, 4),
        };
        const auto program = compile(device, std::array{i, u}, outputs);
        const std::array<int32_t, 5> is{-7, 0, 5, -2147483647 - 1, 9};
        const std::array<uint32_t, 5> us{1, 3, 3, 0, 4294967295u};
        const auto cpu = program.evaluateTyped(std::array<HostArgument, 2>{std::span<const int32_t>(is),
                                                                           std::span<const uint32_t>(us)});
        const auto ints = [&](size_t k) { return std::get<std::vector<int32_t>>(cpu[k]); };
        const auto uints = [&](size_t k) { return std::get<std::vector<uint32_t>>(cpu[k]); };
        expect(ints(0) == std::vector<int32_t>{-20, 1, 16, -2147483647, 28});
        expect(ints(1) == std::vector<int32_t>{-3, 0, 2, -1073741824, 4});
        expect(ints(2) == std::vector<int32_t>{7, 0, -5, -2147483647 - 1, -9});
        expect(ints(3) == std::vector<int32_t>{7, 0, 5, -2147483647 - 1, 9});
        expect(ints(4) == std::vector<int32_t>{-10, 0, 7, -2147483647 - 1, 13});
        expect(uints(5) == std::vector<uint32_t>{1, 6, 3, 0, 4294967295u});
        expect(ints(6) == std::vector<int32_t>{1, 3, 3, 0, -1});
        expect(ints(7) == std::vector<int32_t>{-2147483647 - 1, -7, 0, 5});
        expect(ints(8) == std::vector<int32_t>{-7, -7});
        expect(ints(9) == std::vector<int32_t>{0, 0, 2, -715827882, -4});
        expect(ints(10) == std::vector<int32_t>{INT32_MIN, -7, INT32_MAX, 0});
        expect(ints(11) == std::vector<int32_t>{INT32_MIN, -7, INT32_MIN, 5});
        expect(uints(12) == std::vector<uint32_t>{0, 1, UINT32_MAX, 3});
        expect(uints(13) == std::vector<uint32_t>{0, 1, 0, 3});

        Tensor it(device, {5}, shared, DType::int32), ut(device, {5}, shared, DType::uint32);
        upload(it, std::span<const int32_t>(is));
        upload(ut, std::span<const uint32_t>(us));
        std::vector<Tensor> results;
        std::vector<TensorView> views;
        for (const auto& output : outputs)
            views.push_back(results.emplace_back(device, output.shape(), shared, output.dtype()).view());
        program.run(device, std::array<Argument, 2>{it.view(), ut.view()}, views);
        for (size_t k = 0; k < outputs.size(); ++k) {
            if (outputs[k].dtype() == DType::uint32)
                expect(download<uint32_t>(results[k]) == uints(k)) << "output" << k;
            else
                expect(download<int32_t>(results[k]) == ints(k)) << "output" << k;
        }
        const auto gathered = compile(device, std::array{i}, std::array{table[i]});
        const auto rows = gathered.evaluate(std::array<HostArgument, 1>{std::span<const int32_t>(is)});
        expect(std::ranges::equal(rows[0], std::array{0.f, 10.f, 0.f, 0.f, 0.f}));
        expect(throws<std::invalid_argument>([&] { i + u; }));
        expect(throws<std::invalid_argument>([&] { i + input("f", {5}); }));
        expect(throws<std::invalid_argument>([&] { i * 1.5f; }));
        expect(throws<std::invalid_argument>([&] { -u; }));
    };

    "float16 storage rounds on store and computes at float32 precision"_test = [&] {
        const auto h = input("h", {4}, DType::float16), f = input("f", {4});
        const std::array outputs{h * f, cast(f, DType::float16), h + 1.f, sum(h, 0), cast(f, DType::float16) * 1.f};
        std::optional<Program> compiled;
        try {
            compiled.emplace(compile(device, std::array{h, f}, outputs));
        } catch (const feature_not_available& error) {
            std::cerr << "skipping float16 programs: " << error.what() << '\n';
            return;
        }
        const auto& program = *compiled;
        expect(program.glsl().find("GL_EXT_shader_16bit_storage") != std::string::npos);
        // Half bit patterns for 1.5, -2.25, 1000.5 and the nearest half to 0.1.
        const std::array<uint16_t, 4> halves{0x3e00, 0xc080, 0x63d1, 0x2e66};
        std::array<float, 4> hs{};
        std::ranges::transform(halves, hs.begin(), halfToFloat);
        const std::array fs{2.f, .5f, 3.f, .1f};
        const auto cpu = program.evaluate(std::array<HostArgument, 2>{std::span<const float>(hs), std::span<const float>(fs)});
        for (size_t k = 0; k < 4; ++k)
            expect(cpu[0][k] == hs[k] * fs[k]);
        expect(std::ranges::equal(cpu[1], std::array{2.f, .5f, 3.f, halfToFloat(0x2e66)}));
        expect(std::ranges::equal(cpu[2], std::array{2.5f, -1.25f, 1001.5f, halfToFloat(0x3c66)}));
        expect(cpu[3][0] == 1000.f); // 999.849976 rounds to the nearest half.
        Tensor ht(device, {4}, shared, DType::float16), ft(device, {4}, shared);
        upload(ht, std::span<const uint16_t>(halves));
        upload(ft, std::span<const float>(fs));
        const auto gpu = runFloat(device, program, std::array<Argument, 2>{ht.view(), ft.view()}, outputs);
        for (size_t k = 0; k < outputs.size(); ++k)
            expect(std::ranges::equal(gpu[k], cpu[k])) << "output" << k;
        const auto g = grad(total(h * h), h);
        expect(g.dtype() == DType::float16);
    };

    "uint8 views, casts and indexed arithmetic preserve byte semantics"_test = [&] {
        const auto bytes = input("bytes", {5}, DType::uint8), floats = input("floats", {5});
        const auto indices = tensor::constant({5}, std::array<uint8_t, 5>{0, 0, 1, 1, 3});
        const auto integers = tensor::constant({5}, std::array<int32_t, 5>{-1, 256, 257, 1024, 511});
        const auto wrapped = bytes + 10.f;
        const std::array outputs{wrapped, cast(materialize(wrapped * 3.f), DType::uint32),
                                 sum(bytes, 0), cast(scatter_sum(indices, bytes, 4), DType::uint32),
                                 cast(floats, DType::uint8), cast(integers, DType::uint8),
                                 gather(bytes, indices)};
        std::optional<Program> compiled;
        try {
            compiled.emplace(compile(device, std::array{bytes, floats}, outputs));
        } catch (const feature_not_available& error) {
            std::cerr << "skipping uint8 programs: " << error.what() << '\n';
            return;
        }
        const std::array<uint8_t, 5> data{250, 255, 0, 3, 128};
        const std::array values{-1.f, 200.9f, 256.f, std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()};
        const auto cpu = compiled->evaluateTyped(std::array<HostArgument, 2>{std::span<const uint8_t>(data),
                                                                           std::span<const float>(values)});
        expect(std::get<std::vector<uint8_t>>(cpu[0]) == std::vector<uint8_t>{4, 9, 10, 13, 138});
        expect(std::get<std::vector<uint32_t>>(cpu[1]) == std::vector<uint32_t>{12, 27, 30, 39, 158});
        expect(std::get<std::vector<uint8_t>>(cpu[2]) == std::vector<uint8_t>{124});
        expect(std::get<std::vector<uint32_t>>(cpu[3]) == std::vector<uint32_t>{249, 3, 0, 128});
        expect(std::get<std::vector<uint8_t>>(cpu[4]) == std::vector<uint8_t>{0, 200, 255, 255, 0});
        expect(std::get<std::vector<uint8_t>>(cpu[5]) == std::vector<uint8_t>{255, 0, 1, 0, 255});
        expect(std::get<std::vector<uint8_t>>(cpu[6]) == std::vector<uint8_t>{250, 250, 255, 255, 3});

        Tensor bt(device, {9}, shared, DType::uint8), ft(device, {5}, shared);
        const std::array<uint8_t, 9> interleaved{250, 42, 255, 42, 0, 42, 3, 42, 128};
        upload(bt, std::span<const uint8_t>(interleaved));
        upload(ft, std::span<const float>(values));
        const TensorView strided(bt.view().region(), {5}, {2}, DType::uint8);
        std::vector<Tensor> results;
        std::vector<TensorView> views;
        for (const auto& output : outputs)
            views.push_back(results.emplace_back(device, output.shape(), shared, output.dtype()).view());
        compiled->run(device, std::array<Argument, 2>{strided, ft.view()}, views);
        for (size_t k = 0; k < outputs.size(); ++k) {
            if (outputs[k].dtype() == DType::uint8)
                expect(download<uint8_t>(results[k]) == std::get<std::vector<uint8_t>>(cpu[k])) << "output" << k;
            else
                expect(download<uint32_t>(results[k]) == std::get<std::vector<uint32_t>>(cpu[k])) << "output" << k;
        }
        expect(throws<std::invalid_argument>([&] { bytes + 256.f; }));
    };

    "bfloat16 rounds ties and preserves special values while using float32 arithmetic"_test = [&] {
        const auto b = input("b", {3}, DType::bfloat16), f = input("f", {7});
        const auto narrowed = cast(f, DType::bfloat16);
        const auto g = grad(total(b * b), b);
        const std::array outputs{narrowed, cast(narrowed, DType::float32),
                                 cast(materialize(b + 1.f) - b, DType::float32), g};
        std::optional<Program> compiled;
        try {
            compiled.emplace(compile(device, std::array{b, f}, outputs));
        } catch (const feature_not_available& error) {
            std::cerr << "skipping bfloat16 programs: " << error.what() << '\n';
            return;
        }
        const std::array<uint32_t, 7> bits{0x3f808000, 0x3f818000, 0xbf808000, 0x80000000,
                                           0x7f800000, 0x7f800001, 0x7f7fffff};
        const auto asFloat = [](uint32_t word) { return std::bit_cast<float>(word); };
        std::array<float, 7> values{};
        std::ranges::transform(bits, values.begin(), asFloat);
        const std::array<uint16_t, 7> expected{0x3f80, 0x3f82, 0xbf80, 0x8000, 0x7f80, 0x7fc0, 0x7f80};
        const std::array inputFloats{256.f, -2.f, .25f};
        const auto cpu = compiled->evaluate(std::array<HostArgument, 2>{std::span<const float>(inputFloats),
                                                                      std::span<const float>(values)});
        for (size_t i = 0; i < expected.size(); ++i) {
            expect(std::bit_cast<uint32_t>(cpu[0][i]) == (uint32_t(expected[i]) << 16));
            expect(std::bit_cast<uint32_t>(cpu[1][i]) == (uint32_t(expected[i]) << 16));
        }
        expect(cpu[2] == std::vector{1.f, 1.f, 1.f});
        expect(cpu[3] == std::vector{512.f, -4.f, .5f});

        Tensor bt(device, {3}, shared, DType::bfloat16), ft(device, {7}, shared);
        const std::array<uint16_t, 3> inputBits{0x4380, 0xc000, 0x3e80};
        upload(bt, std::span<const uint16_t>(inputBits));
        upload(ft, std::span<const float>(values));
        Tensor converted(device, {7}, shared, DType::bfloat16), widened(device, {7}, shared),
               math(device, {3}, shared), gradient(device, {3}, shared, DType::bfloat16);
        compiled->run(device, std::array<Argument, 2>{bt.view(), ft.view()},
                      std::array{converted.view(), widened.view(), math.view(), gradient.view()});
        expect(std::ranges::equal(download<uint16_t>(converted), expected));
        const auto wide = download<float>(widened);
        for (size_t i = 0; i < expected.size(); ++i)
            expect(std::bit_cast<uint32_t>(wide[i]) == (uint32_t(expected[i]) << 16));
        expect(download<float>(math) == cpu[2]);
        expect(download<uint16_t>(gradient) == std::vector<uint16_t>{0x4400, 0xc080, 0x3f00});
    };
}

void testDynamic(Device& device) {
    "runtime scatter clears its destination on replay and skips invalid signed indices"_test = [&] {
        const auto n = dim("sources"), bins = dim("bins");
        const auto ids = input("destinations", {n}, DType::int32), values = input("values", {n, 2});
        const auto program = compile(device, std::array{ids, values}, std::array{scatter_sum(ids, values, bins)});
        expect(program.shaders().size() == 2_u);
        constexpr uint32_t count = 4096;
        Tensor indices(device, {count}, shared, DType::int32), data(device, {count, 2}, shared);
        std::vector<float> pairs(count * 2);
        for (uint32_t i = 0; i < count; ++i) {
            pairs[2 * i] = .25f;
            pairs[2 * i + 1] = -.5f;
        }
        upload(data, std::span<const float>(pairs));
        std::vector<int32_t> destinations(count);
        for (uint32_t rows : {3u, 7u}) {
            Tensor output(device, {rows, 2}, shared);
            Sequence replay;
            replay.append(program, std::array<Argument, 2>{indices.view(), data.view()}, std::array{output.view()});
            for (int32_t target : {0, 1}) {
                for (uint32_t i = 0; i < count; i += 4) {
                    destinations[i] = -1;
                    destinations[i + 1] = int32_t(rows);
                    destinations[i + 2] = destinations[i + 3] = target;
                }
                std::vector<float> expected(rows * 2);
                expected[2 * target] = .25f * (count / 2);
                expected[2 * target + 1] = -.5f * (count / 2);
                upload(indices, std::span<const int32_t>(destinations));
                replay.run(device, 2);
                expect(download<float>(output) == expected);
            }
        }
    };

    "runtime reduction axes share a compiled program across block boundaries and strided tails"_test = [&] {
        const auto x = input("x", {3, dim("width"), 2});
        const std::array outputs{sum(x, 1) + 2.f, mean(x, 1), norm(x, 1), amin(x, 1), amax(x, 1),
                                 cast(sum(cast(x, DType::uint8), 1), DType::float32)};
        const auto program = compile(device, std::array{x}, outputs);
        for (uint32_t width : {1u, 511u, 512u, 1025u, 65537u, 3u}) {
            Tensor storage(device, {width, 2, 3}, shared);
            TensorView view(storage.view().region(), {3, width, 2}, {1, 6, 3});
            std::vector<float> packed(6 * width), transposed(packed.size());
            for (uint32_t row = 0; row < 3; ++row)
                for (uint32_t k = 0; k < width; ++k)
                    for (uint32_t col = 0; col < 2; ++col)
                        packed[2 * (row * width + k) + col] = transposed[6 * k + 3 * col + row] =
                            k + 1 == width ? float(8 * row) - 7.f : float(int((k + col) % 5) - 2);
            upload(storage, std::span<const float>(transposed));
            const auto cpu = program.evaluate(std::array<HostArgument, 1>{std::span<const float>(packed)});
            const auto gpu = runFloat(device, program, std::array<Argument, 1>{view}, outputs);
            for (size_t i = 0; i < outputs.size(); ++i)
                expect(allNear(gpu[i], cpu[i])) << "width" << width << "output" << i;
        }
    };

    "bound sequences retain different reduction depths and scratch regions"_test = [&] {
        const auto x = input("x", {dim("width")}), y = input("y", {dim("height")});
        const auto program = compile(device, std::array{x, y}, std::array{sum(x, 0) - sum(full(y.shape(), 1.f), 0)});
        Tensor one(device, {1}, shared);
        const std::array value{1.f};
        upload(one, std::span<const float>(value));
        const std::array widths{1025u, 1u, 511u, 65537u, 2097153u};
        const std::array dispatchCounts{2u, 1u, 3u, 6u, 5u};
        std::vector<Tensor> results;
        Sequence sequence;
        for (size_t i = 0; i < widths.size(); ++i) {
            const auto a = widths[i], b = widths[(i + 1) % widths.size()];
            const std::array<Argument, 2> inputs{TensorView(one.view().region(), {a}, {0}), TensorView(one.view().region(), {b}, {0})};
            const std::array outputs{results.emplace_back(device, Shape{}, shared).view()};
            DispatchCounter frame;
            program.record(frame, inputs, outputs);
            expect(frame.count == dispatchCounts[i]) << "widths" << a << b;
            sequence.append(program, inputs, outputs);
        }
        sequence.run(device, 2);
        for (size_t i = 0; i < widths.size(); ++i)
            expect(download<float>(results[i])[0] == float(widths[i]) - float(widths[(i + 1) % widths.size()]));
    };

    "blocked reductions resize partials when a named batch changes"_test = [&] {
        constexpr uint32_t width = 1025;
        const auto x = input("x", {dim("rows"), width});
        const auto program = compile(device, std::array{x}, std::array{sum(x, 1), sum(x, 0)});
        for (uint32_t rows : {2u, 9u, 1u}) {
            Tensor values(device, {rows, width}, shared), rowSums(device, {rows}, shared), colSums(device, {width}, shared);
            std::vector<float> data(rows * width);
            for (uint32_t row = 0; row < rows; ++row)
                std::fill_n(data.begin() + row * width, width, float(row + 1));
            upload(values, std::span<const float>(data));
            program.run(device, std::array<Argument, 1>{values.view()}, std::array{rowSums.view(), colSums.view()});
            const auto sums = download<float>(rowSums);
            for (uint32_t row = 0; row < rows; ++row) expect(sums[row] == float((row + 1) * width));
            expect(download<float>(colSums) == std::vector<float>(width, float(rows * (rows + 1) / 2)));
        }
    };

    "dynamic extents bind at run time and grow scratch storage"_test = [&] {
        const auto n = dim("particles"), edges = dim("edges");
        expect(dim("particles") == n && isDynamic(n) && dimName(n) == "particles");
        const auto x = input("x", {n, 3}), v = input("v", {n, 3}), e = input("e", {edges, 2}, DType::uint32);
        const auto dt = parameter("dt");
        const auto moved = materialize(x + dt * v);
        const auto counts = scatter_sum(select(e, 1, 0), full({edges}, 1), n);
        const std::array outputs{moved * 2.f, norm(v, 1), counts, x - unsqueeze(mean(x, 0), 0),
                                 total(moved), matmul(x, transpose(v, 0, 1))};
        expect(outputs[5].shape() == Shape{n, n});
        const auto program = compile(device, std::array{x, v, e, dt}, outputs);
        expect(program.workgroups() == std::array<uint32_t, 3>{0, 0, 0});
        for (uint32_t particles : {5u, 200u, 3u}) {
            const uint32_t links = particles + 7;
            std::vector<float> xs(particles * 3), vs(particles * 3);
            std::vector<uint32_t> es(links * 2);
            for (size_t i = 0; i < xs.size(); ++i) {
                xs[i] = std::sin(float(i)) * 3;
                vs[i] = std::cos(float(i) * .7f);
            }
            for (size_t i = 0; i < es.size(); ++i)
                es[i] = uint32_t(i * 7 % (particles + 1));
            const auto cpu = program.evaluate(std::array<HostArgument, 4>{
                std::span<const float>(xs), std::span<const float>(vs), std::span<const uint32_t>(es), .25f});
            expect(cpu[2].size() == particles && cpu[5].size() == particles * particles);
            std::vector<float> histogram(particles);
            for (uint32_t k = 0; k < links; ++k)
                if (es[2 * k] < particles)
                    histogram[es[2 * k]] += 1;
            expect(cpu[2] == histogram);
            Tensor xt(device, {particles, 3}, shared), vt(device, {particles, 3}, shared);
            Tensor et(device, {links, 2}, shared, DType::uint32);
            upload(xt, std::span<const float>(xs));
            upload(vt, std::span<const float>(vs));
            upload(et, std::span<const uint32_t>(es));
            std::vector<Tensor> results;
            std::vector<TensorView> views;
            for (const auto& shape : {Shape{particles, 3}, Shape{particles}, Shape{particles}, Shape{particles, 3},
                                      Shape{}, Shape{particles, particles}})
                views.push_back(results.emplace_back(device, shape, shared).view());
            program.run(device, std::array<Argument, 4>{xt.view(), vt.view(), et.view(), .25f}, views);
            for (size_t k = 0; k < outputs.size(); ++k)
                expect(allNear(download<float>(results[k]), cpu[k], 1e-4f)) << "output" << k << "particles" << particles;
            if (particles == 3)
                expect(throws<std::invalid_argument>([&] {
                    Tensor wrong(device, {4, 3});
                    program.run(device, std::array<Argument, 4>{xt.view(), wrong.view(), et.view(), .25f}, views);
                }));
        }
        expect(throws<std::invalid_argument>([&] { select(input("y", {n, 2}), 0, 0); }));
        expect(throws<std::invalid_argument>([&] { input("y", {n, 2}) + input("z", {4, 2}); }));
    };
}

void testControl(Device& device) {
    "stream chains fuse across independent writes and share a chunk's payload and count"_test = [&] {
        Tensor source(device, {4}, shared), output(device, {4}, shared), independent(device, {4}, shared);
        StreamGraph graph(device);
        auto first = graph.stream({4}), relay = graph.stream({4});
        const auto x = graph.input(source.view());
        first.write(x + 1.f, cast(select(x, 0, 0), DType::uint32));
        graph.output(x * 2.f, independent.view());
        relay.write(first.read());
        const auto chunk = relay.read();
        graph.output((chunk + chunk) * cast(chunk.count, DType::float32), output.view());
        const auto sequence = graph.compile();

        DispatchCounter frame;
        sequence.record(frame);
        expect(frame.count == 2_u);
        for (float head : {0.f, 2.f, 7.f}) {
            upload(source, std::span<const float>(std::array{head, 1.f, 2.f, 3.f}));
            sequence.run(device);
            const auto scale = 2.f * std::min(head, 4.f);
            expect(download<float>(output) == std::vector<float>{(head + 1.f) * scale, 2 * scale, 3 * scale, 4 * scale});
            expect(download<float>(independent) == std::vector<float>{2 * head, 2.f, 4.f, 6.f});
        }
    };

    "conditional sequence retains its compiled stream body and schedules a later producer"_test = [&] {
        Sequence sequence;
        Tensor gate(device, {1}, shared), result(device, {2}, shared), rows(device, {}, shared, DType::uint32);
        upload(gate, std::span<const float>(std::array{1.f}));
        {
            StreamGraph graph(device);
            auto stream = graph.stream({2}, 1);
            auto relay = graph.stream({2}, 1);
            const auto first = stream.read();
            const auto batch = relay.read();
            graph.output(batch + 2.f, result.view());
            graph.output(batch.count, rows.view());
            relay.write(first);
            stream.write(full({2}, 5.f), full({}, 1, DType::uint32));
            sequence.appendIf(gate.view(), graph.compile());
        }
        sequence.run(device);
        expect(download<float>(result) == std::vector<float>{7.f, 7.f});
        expect(download<uint32_t>(rows) == std::vector<uint32_t>{1});

        StreamGraph expired(device);
        {
            Tensor source(device, {2});
            expired.output(expired.input(source.view()), result.view());
        }
        expect(throws<std::logic_error>([&] { expired.compile(); }));
    };

    "sequences branch and loop on conditions computed on the GPU"_test = [&] {
        const auto x = input("x", {1});
        auto copy = compile(device, std::array{x}, std::array{x});
        auto increment = compile(device, std::array{x}, std::array{x + 1.f});
        auto newton = compile(device, std::array{x}, std::array{.5f * (x + 2.f / x)});
        auto unconverged = compile(device, std::array{x}, std::array{greater(abs(x * x - 2.f), 1e-6f)});
        auto belowThree = compile(device, std::array{x}, std::array{less(x, 3.f)});
        auto belowTwo = compile(device, std::array{x}, std::array{less(x, 2.f)});
        auto zero = compile(device, std::array{x}, std::array{x * 0.f});
        const auto view = [](const Tensor& tensor) { return std::array{tensor.view()}; };
        const auto args = [](const Tensor& tensor) { return std::array<Argument, 1>{tensor.view()}; };

        Tensor estimate(device, {1}, shared), next(device, {1}), flag(device, {1}, shared), passes(device, {1}, shared);
        upload(estimate, std::span<const float>(std::array{1.f}));
        upload(passes, std::span<const float>(std::array{0.f}));
        Sequence body;
        body.append(newton, args(estimate), view(next));
        body.append(copy, args(next), view(estimate));
        body.append(increment, args(passes), view(next));
        body.append(copy, args(next), view(passes));
        body.append(unconverged, args(estimate), view(flag));
        Sequence solve;
        solve.append(unconverged, args(estimate), view(flag));
        solve.appendWhile(flag.view(), body, 50);
        solve.run(device);
        expect(near(download<float>(estimate)[0], std::sqrt(2.f), 1e-6f));
        const auto iterations = download<float>(passes)[0];
        expect(iterations >= 3.f && iterations <= 6.f) << iterations;
        expect(download<float>(flag)[0] == 0.f);
        solve.run(device, 2); // Converged: the loop is entered but its body is skipped.
        expect(download<float>(passes)[0] == iterations);

        Tensor gate(device, {1}, shared), counter(device, {1}, shared);
        upload(counter, std::span<const float>(std::array{0.f}));
        Sequence bump;
        bump.append(increment, args(counter), view(next));
        bump.append(copy, args(next), view(counter));
        Sequence branch;
        branch.appendIf(gate.view(), bump);
        for (float open : {0.f, 1.f, -0.f, 2.f}) {
            upload(gate, std::span<const float>(std::array{open}));
            branch.run(device);
        }
        expect(download<float>(counter)[0] == 2.f);

        // while (a < 3) { a += 1; b = 0; while (b < 2) { b += 1; total += 1; } }
        Tensor a(device, {1}, shared), b(device, {1}, shared), sum(device, {1}, shared);
        Tensor outer(device, {1}, shared), inner(device, {1}, shared);
        for (const auto* tensor : {&a, &b, &sum})
            upload(*tensor, std::span<const float>(std::array{0.f}));
        Sequence innerBody, outerBody, program;
        innerBody.append(increment, args(b), view(next));
        innerBody.append(copy, args(next), view(b));
        innerBody.append(increment, args(sum), view(next));
        innerBody.append(copy, args(next), view(sum));
        innerBody.append(belowTwo, args(b), view(inner));
        outerBody.append(increment, args(a), view(next));
        outerBody.append(copy, args(next), view(a));
        outerBody.append(zero, args(a), view(b));
        outerBody.append(belowTwo, args(b), view(inner));
        outerBody.appendWhile(inner.view(), innerBody, 10);
        outerBody.append(belowThree, args(a), view(outer));
        program.append(belowThree, args(a), view(outer));
        program.appendWhile(outer.view(), outerBody, 10);
        program.submit(device)->wait();
        expect(download<float>(a)[0] == 3.f && download<float>(b)[0] == 2.f && download<float>(sum)[0] == 6.f);

        Tensor halfFlag(device, {1}, {}, DType::float16);
        expect(throws<std::invalid_argument>([&] { program.appendIf(halfFlag.view(), bump); }));
    };
}

void testCuda(Device& device) {
    "importable CUDA memory aliases a Vulkan buffer and outlives its CUDA handle"_test = [&] {
        const auto sharing = device.cudaSharing();
        if (!sharing.deviceIndex) {
            std::cerr << "skipping CUDA import: " << sharing.unavailableReason << '\n';
            return;
        }
        auto* pointer = static_cast<char*>(allocateCudaMemory(4096, *sharing.deviceIndex));
        if (!pointer) {
            std::cerr << "skipping CUDA import: the allocator is unavailable\n";
            return;
        }
        const auto allocation = findCudaAllocation(pointer + 100);
        expect(allocation && allocation->base == pointer && allocation->size >= 4096);
        expect(!findCudaAllocation(pointer + allocation->size));
        const auto region = importCudaBuffer(device, pointer + 256);
        auto* buffer = region.buffer;
        expect(buffer->size() == allocation->size && region.byteOffset == 256 &&
               region.byteSize == allocation->size - 256);
        const TensorView values({buffer, region.byteOffset, 16}, {4});
        const std::array data{1.f, 2.f, 3.f, 4.f};
        buffer->setData(256, reinterpret_cast<const char*>(data.data()), sizeof(data));
        const auto x = input("x", {4});
        const auto program = compile(device, std::array{x}, std::array{x * 2.f});
        Tensor out(device, {4}, shared);
        program.run(device, std::array<Argument, 1>{values}, std::array{out.view()});
        expect(std::ranges::equal(download<float>(out), std::array{2.f, 4.f, 6.f, 8.f}));
        freeCudaMemory(pointer);
        expect(!findCudaAllocation(pointer));
        program.run(device, std::array<Argument, 1>{values}, std::array{out.view()});
        expect(std::ranges::equal(download<float>(out), std::array{2.f, 4.f, 6.f, 8.f}));
        expect(throws<std::invalid_argument>([&] { importCudaBuffer(device, pointer); }));
    };
}

} // namespace

int main(int argc, char** argv) {
    using TestGroup = std::pair<std::string_view, void (*)(Device&)>;
    constexpr std::array groups{
        TestGroup{"autodiff", testAutodiff},
        TestGroup{"joints", testJoints},
        TestGroup{"plane_friction", [](Device& device) { testFriction(device, false); }},
        TestGroup{"sdf_friction", [](Device& device) { testFriction(device, true); }},
        TestGroup{"execution", testExecution},
        TestGroup{"math", testMath},
        TestGroup{"shapes", testShapes},
        TestGroup{"types", testTypes},
        TestGroup{"dynamic", testDynamic},
        TestGroup{"control", testControl},
        TestGroup{"cuda", testCuda},
    };
    const auto selected = argc == 2 ? std::ranges::find(groups, argv[1], &TestGroup::first) : groups.end();
    if (argc > 2 || (argc == 2 && selected == groups.end())) {
        std::cerr << "Usage: " << argv[0] << " [group]\nAvailable groups:";
        for (const auto& [name, run] : groups)
            std::cerr << ' ' << name;
        std::cerr << '\n';
        return 2;
    }

    std::unique_ptr<Device> device;
    try {
        device = Device::create(true);
    } catch (const feature_not_available& error) {
        std::cerr << error.what() << '\n';
        return 77;
    }

    if (selected != groups.end()) {
        selected->second(*device);
    } else {
        for (const auto& [name, run] : groups)
            run(*device);
    }
}
