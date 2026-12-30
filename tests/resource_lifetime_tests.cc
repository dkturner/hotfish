// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <thread>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <hotfish/hotfish.hpp>

#include "ut.hpp"

namespace {

constexpr auto vertexShader = R"glsl(#version 450
layout(location = 0) in vec2 position;
void main() {
    gl_Position = vec4(position, 0.0, 1.0);
}
)glsl";

constexpr auto fragmentShader = R"glsl(#version 450
layout(set = 0, binding = 0) uniform Color { vec4 value; } color;
layout(location = 0) out vec4 fragColor;
void main() {
    fragColor = color.value;
}
)glsl";

void testGroupRetirement(hotfish::Window& window) {
    using namespace boost::ut;

    struct DestructionCounts {
        int pipelines = 0;
        int descriptors = 0;
    };
    auto destroyed = std::make_shared<DestructionCounts>();
    auto* pass = window.addRenderPass();
    auto* subpass = pass->addSubpass();
    constexpr std::array vertices{-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
    constexpr std::array color{0.2f, 0.4f, 0.8f, 1.0f};

    // Reuse the same render pass after each group retires.
    for (int iteration = 0; iteration != 2; ++iteration) {
        auto group = window.addResourceGroup();
        auto assets = group->addResourceGroup();
        auto* verticesBuffer = assets->allocateBuffer(sizeof(vertices));
        verticesBuffer->setData(vertices.begin(), vertices.end());

        auto descriptors = assets->addDescriptorSet();
        auto uniform = descriptors->addUniform<decltype(color)>();
        descriptors->addDisposalCallback([destroyed](auto*) { ++destroyed->descriptors; });
        auto* descriptorSet = descriptors->create();

        auto builder = group->addPipeline();
        builder->vertexShader(vertexShader);
        builder->fragmentShader(fragmentShader);
        builder->depthTest(false);
        builder->addVertexBinding(0, hotfish::DType::float32, {2});
        builder->addDescriptorSet(descriptorSet);
        builder->addDisposalCallback([destroyed](auto*) { ++destroyed->pipelines; });
        auto* pipeline = builder->attach(subpass);

        hotfish::DrawScope frame(&window);
        frame->setUniform(descriptorSet, uniform, color);
        frame->pipeline(pipeline);
        frame->descriptorSet(0, descriptorSet);
        frame->vertexBuffer(verticesBuffer);
        frame->drawVertices(3);

        // The group closes before submission, while the frame still needs its
        // pipeline and its child group's descriptor set and vertex buffer.
        group.reset();
        expect(assets->parent() == nullptr)
            << "the child group still points to its destroyed parent" << fatal;
        expect(throws<std::runtime_error>([&] {
            assets->allocateBuffer(sizeof(vertices));
        })) << "closing a group left a child group open" << fatal;
        expect(eq(destroyed->pipelines, iteration) && eq(destroyed->descriptors, iteration))
            << "closing the group destroyed a resource in the recording frame" << fatal;

        auto submitted = std::move(frame);
        expect(throws<std::logic_error>([&] { (void)*frame; }))
            << "a moved-from scope exposed a drawing context" << fatal;
        std::shared_ptr<hotfish::ComputeSubmission> completion;
        bool gpu = false;
        if (iteration == 0) {
            submitted.present();
        } else {
            gpu = submitted->enableProfiling();
            completion = submitted.submit();
        }
        expect(throws<std::logic_error>([&] { (void)*submitted; }))
            << "a presented scope exposed a drawing context" << fatal;
        expect(eq(destroyed->pipelines, iteration) && eq(destroyed->descriptors, iteration))
            << "submitting the frame destroyed a resource before its fence was collected" << fatal;
        window.waitIdle();
        if (completion) {
            auto profile = completion->profile().value();
            expect(profile.gpuMilliseconds.has_value() == gpu);
            if (gpu) expect(profile.passes.at(0).label == "render");
        }
        expect(eq(destroyed->pipelines, iteration + 1) && eq(destroyed->descriptors, iteration + 1))
            << "the completed frame did not release the group" << fatal;
    }
}

}  // namespace

int main() {
    using namespace boost::ut;

    std::unique_ptr<hotfish::Window> window;
    try {
        window = hotfish::Window::create(hotfish::validationEnabled, "Hotfish lifetime test", 160, 120);
    } catch (const std::runtime_error& error) {
        std::string_view message(error.what());
        if (message == "failed to initialize GLFW" || message == "failed to create GLFW window" ||
            message == "no suitable devices found" || message == "failed to find GPUs with Vulkan support!") {
            std::cout << "Skipping the Vulkan lifetime test because " << message << '\n';
            return 77;
        }
        throw;
    }
    "resource_group_retirement"_test = [&] {
        testGroupRetirement(*window);
    };
    "resize_restore_close_in_flight"_test = [&] {
        using namespace std::chrono_literals;
        auto draw = [&] {
            window->pollEvents();
            hotfish::DrawScope frame(window.get());
            return frame->framebufferSize();
        };
        auto original = draw();
        for (int width : {240, 336, 384}) {
            window->resize(width, 208);
            draw();
        }
        window->minimize();
        for (int i = 0; i < 10; ++i) {
            window->pollEvents();
            std::this_thread::sleep_for(10ms);
        }
        window->restore();
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        hotfish::Size2D size{};
        do {
            size = draw();
        } while (size == original && std::chrono::steady_clock::now() < deadline);
        expect(size != original && size.width > 0 && size.height > 0);
        expect(throws<std::invalid_argument>([&] { window->resize(0, 1); }));
        window->close();
        expect(window->shouldClose());
    };
}
