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

    auto device = hotfish::Device::create();
    const auto x = hotfish::tensor::parameter("x");
    auto program = hotfish::tensor::compile(*device, std::array{x}, std::array{x * 2.0f});
    const std::array<hotfish::tensor::HostArgument, 1> args{3.0f};
    const auto results = program.evaluate(args);
    return results.size() == 1 && results.front().size() == 1 && results.front().front() == 6.0f ? 0 : 1;
}
