// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <future>
#include <hotfish/hotfish.hpp>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace hotfish;

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void siblings(ResourceGroup& parent) {
    std::vector<std::future<void>> tasks;
    for (int i = 0; i < 6; ++i)
        tasks.push_back(std::async(std::launch::async, [&parent] {
            for (int j = 0; j < 100; ++j) {
                auto group = parent.addResourceGroup();
                auto nested = group->addResourceGroup();
                check(group->parent() == &parent && nested->parent() == group.get(), "incorrect parent");
                group.reset();
                check(!nested->parent(), "closed parent still attached");
            }
        }));
    for (auto& task : tasks) task.get();
}

Image* texture(ResourceGroup& group) {
    const ImageDescriptor desc{ImageFormat::RGBA32, 16, 16, 1, 1, 0, false};
    const std::array<char, 16 * 16 * 4> pixels{};
    auto* image = group.loadImage(desc, pixels.data());
    check(image->mipLevels() == 5, "incomplete mip chain");
    return image;
}

void asynchronousRetirement(Device& device) {
    using namespace std::chrono_literals;
    auto* gate = device.createSemaphore(0);
    DrawScope frame(&device);
    frame->wait(gate, 1);
    auto blocked = frame.submit();
    auto task = std::async(std::launch::async, [&] {
        auto group = device.addResourceGroup();
        texture(*group);
        // Release the group even though this upload is still queued behind the frame.
    });
    const auto status = task.wait_for(3s);
    gate->signal(1);
    task.get();
    blocked->wait();
    check(status == std::future_status::ready, "upload blocked on the graphics queue");
}

struct Assets {
    std::unique_ptr<ResourceGroup> group;
    Buffer* input;
};

void concurrentTransfers(Device& device) {
    auto shader = Shader::compile(R"(#version 450
        layout(local_size_x = 1) in;
        layout(set=0, binding=0) readonly buffer Input { uint x; };
        layout(set=0, binding=1) writeonly buffer Output { uint y; };
        void main() { y = x; }
    )",
                                  ShaderType::compute);
    auto* pipeline = device.addComputePipeline(shader, 2);
    auto* output = device.allocateBuffer(4, BufferUsageFlag::Shared | BufferUsageFlag::Storage);
    std::vector<std::future<Assets>> tasks;
    for (unsigned i = 0; i < 6; ++i) {
        tasks.push_back(std::async(std::launch::async, [&, i] {
            auto group = device.addResourceGroup();
            auto* input = group->allocateBuffer(4);
            auto batch = i % 2 ? std::optional(group->uploadBatch()) : std::nullopt;
            for (uint32_t j = 0; j < 16; ++j) {
                texture(*group);
                uint32_t value = i * 100 + j;
                input->setData(0, reinterpret_cast<const char*>(&value), 4);
            }
            if (batch) batch->submit();
            return Assets{std::move(group), input};
        }));
    }
    for (int i = 0; i < 10; ++i) DrawScope(&device).submit();
    for (unsigned i = 0; i < tasks.size(); ++i) {
        auto assets = tasks[i].get();
        std::array bindings{ComputeBinding{{assets.input, 0, 4}, ComputeAccess::read},
                            ComputeBinding{{output, 0, 4}, ComputeAccess::write}};
        ComputeDispatch command{pipeline, bindings};
        uint32_t actual = 0;
        {
            auto unfinished = assets.group->uploadBatch();
            try {
                device.dispatch(command);
                throw std::runtime_error("dispatch accepted an unfinished batch");
            } catch (const std::logic_error&) {
            }
            unfinished.submit();
        }
        device.dispatch(command);
        output->getData(0, reinterpret_cast<char*>(&actual), 4);
        check(actual == i * 100 + 15, "incorrect first-use compute read");
        // Subsequent updates must order against reads on the main queue.
        uint32_t update = 999;
        assets.input->setData(0, reinterpret_cast<const char*>(&update), 4);
        DrawScope frame(&device);
        frame->dispatch(command);
        assets.group.reset();
        frame.submit()->wait();
        output->getData(0, reinterpret_cast<char*>(&actual), 4);
        check(actual == update, "incorrect frame read after update");
    }
}

}  // namespace

int main() try {
    auto device = Device::create(true, true);
    siblings(*device);
    {
        auto group = device->addResourceGroup();
        auto first = group->uploadBatch();
        texture(*group);
        first.cancel();
        auto second = group->uploadBatch();
        texture(*group);
        group.reset();
        try {
            second.submit();
            throw std::runtime_error("submitted after group close");
        } catch (const std::logic_error&) {
        }
    }
    {
        auto group = device->addResourceGroup();
        const auto before = device->uploadStats();
        auto batch = group->uploadBatch();
        for (int i = 0; i < 100; ++i) texture(*group);
        check(device->uploadStats().submissions == before.submissions, "unexpected early submission");
        batch.submit();
        const auto stats = device->uploadStats();
        check(stats.submissions == before.submissions + 1 && stats.bytes > before.bytes, "expected one batch");
    }
    asynchronousRetirement(*device);
    concurrentTransfers(*device);
    // Destroying the device also drains uploads with no subsequent frame.
    auto secondary = Device::create(true, true);
    auto unfinished = secondary->addResourceGroup();
    texture(*unfinished);
    unfinished.reset();
    secondary.reset();
    device->waitIdle();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return std::string_view(error.what()) == "no Vulkan graphics and compute device found" ? 77 : 1;
}
