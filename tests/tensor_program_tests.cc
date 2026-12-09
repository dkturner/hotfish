// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/tensor.hpp>
#include <hotfish/physics.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string_view>
#include <utility>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::tensor;

namespace {

using namespace boost::ut;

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

void testAutodiff(Device& device) {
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
        expect(std::ranges::equal(download<float>(lengths), expectedNorm));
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

} // namespace

int main(int argc, char** argv) {
    using TestGroup = std::pair<std::string_view, void (*)(Device&)>;
    constexpr std::array groups{
        TestGroup{"autodiff", testAutodiff},
        TestGroup{"joints", testJoints},
        TestGroup{"plane_friction", [](Device& device) { testFriction(device, false); }},
        TestGroup{"sdf_friction", [](Device& device) { testFriction(device, true); }},
        TestGroup{"execution", testExecution},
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
