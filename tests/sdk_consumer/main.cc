// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <hotfish/canvas.hpp>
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
