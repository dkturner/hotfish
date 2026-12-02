#include <hotfish/tensor.hpp>

#include <array>
#include <cmath>
#include <iostream>

#include "ut.hpp"

using namespace hotfish;
using namespace hotfish::tensor;

int main() {
    std::unique_ptr<Device> device;
    try {
        device = Device::create(true);
    } catch (const feature_not_available& error) {
        std::cerr << error.what() << "\n";
        return 77;
    }

    using namespace boost::ut;
    "fused Euler program agrees with the CPU and accepts new bindings"_test = [&] {
        constexpr uint32_t n = 65;
        const Shape vectors{n, 3}, masses{n, 1};
        const auto x = input("position", vectors), v = input("velocity", vectors);
        const auto f = input("force", vectors), m = input("mass", masses);
        const auto dt = parameter("dt");
        const auto v1 = v + dt * f / m;
        auto program = compile(*device, std::array{x, v, f, m, dt}, std::array{x + dt * v1, v1});
        expect(program.workgroups()[0] == 4_u);
        expect(program.glsl().find("b4.data[i] =") != std::string::npos);
        expect(program.glsl().find("b5.data[i] =") != std::string::npos);

        constexpr auto hostVisible = BufferUsageFlag::Storage | BufferUsageFlag::Shared;
        Tensor positions(*device, vectors, hostVisible), velocity(*device, vectors, hostVisible);
        Tensor force(*device, vectors, hostVisible), nextPosition(*device, vectors, hostVisible);
        Tensor nextVelocity(*device, vectors, hostVisible), secondPosition(*device, vectors, hostVisible);
        Tensor secondVelocity(*device, vectors, hostVisible), mass(*device, {n, 2}, hostVisible);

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
        auto* pipeline = device->addComputePipeline(shader, 1);
        const std::array bindings{ComputeBinding{force.view().region(), ComputeAccess::write}};
        device->dispatch({pipeline, bindings, {}, program.workgroups()});

        const auto close = [](float a, float b) { return std::abs(a - b) <= 2e-5f; };
        auto check = [&](const Tensor& x0, const Tensor& v0, float step,
                         const Tensor& x1, const Tensor& v1) {
            const std::array<Argument, 5> inputs{x0.view(), v0.view(), force.view(), massView, step};
            const std::array outputs{x1.view(), v1.view()};
            const std::array<HostArgument, 5> referenceInputs{
                std::span<const float>(hostX), std::span<const float>(hostV),
                std::span<const float>(hostF), std::span<const float>(hostM), step};
            const auto reference = program.evaluate(referenceInputs);
            program.run(*device, inputs, outputs);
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
            program.run(*device, inputs, std::array{positions.view(), nextVelocity.view()});
        }));
    };
}
