// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "../hotfish/common.hpp"
#include <hotfish/tensor.hpp>

#include <array>
#include <chrono>
#include <random>
#include <string_view>

using namespace hotfish;
using namespace hotfish::tensor;

namespace {

void check(VkResult result) {
    if (result != VK_SUCCESS)
        throw std::runtime_error("benchmark Vulkan call failed: " + std::to_string(result));
}

// Queue both timestamp markers and the entire batch before opening the timeline
// gate. Host recording, descriptor allocation and submission latency are outside it.
double gpuTime(Device& device, const Sequence& sequence) {
    auto& vk = dynamic_cast<IVulkanDevice&>(device);
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vk.vkPhysicalDevice(), &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(vk.vkPhysicalDevice(), &count, families.data());
    const auto bits = families.at(vk.vkGraphicsQueueFamily()).timestampValidBits;
    if (!bits)
        throw std::runtime_error("compute queue does not support GPU timestamps");
    const uint64_t mask = UINT64_MAX >> (64 - bits);
    const auto period = vk.vkDeviceProperties()->limits.timestampPeriod;

    auto resources = device.addResourceGroup();
    auto* gate = static_cast<ISemaphore*>(resources->createSemaphore());
    VkQueryPool queries{};
    VkQueryPoolCreateInfo queryInfo{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                    .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    check(vkCreateQueryPool(vk.vkDevice, &queryInfo, nullptr, &queries));
    DisposalGuard cleanup;
    cleanup.guard([&] { vkDestroyQueryPool(vk.vkDevice, queries, nullptr); });
    std::array<VkCommandBuffer, 2> markers{};
    VkCommandBufferAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vk.vkCommandPool(), .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2};
    check(vkAllocateCommandBuffers(vk.vkDevice, &alloc, markers.data()));
    cleanup.guard([&, pool = alloc.commandPool, markers] { vkFreeCommandBuffers(vk.vkDevice, pool, 2, markers.data()); });
    VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(markers[0], &begin));
    vkCmdResetQueryPool(markers[0], queries, 0, 2);
    vkCmdWriteTimestamp(markers[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
    check(vkEndCommandBuffer(markers[0]));
    check(vkBeginCommandBuffer(markers[1], &begin));
    vkCmdWriteTimestamp(markers[1], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
    check(vkEndCommandBuffer(markers[1]));

    constexpr uint32_t repetitions = 64;
    std::vector<double> samples;
    for (uint64_t round = 1; round <= 14; ++round) {
        VkTimelineSemaphoreSubmitInfo timeline{.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &round};
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkSubmitInfo start{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &timeline,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &gate->vkSemaphore, .pWaitDstStageMask = &stage,
            .commandBufferCount = 1, .pCommandBuffers = &markers[0]};
        VkSubmitInfo stop{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1, .pCommandBuffers = &markers[1]};
        check(vkQueueSubmit(vk.vkGraphicsQueue(), 1, &start, VK_NULL_HANDLE));
        try {
            sequence.submit(device, repetitions);
            check(vkQueueSubmit(vk.vkGraphicsQueue(), 1, &stop, VK_NULL_HANDLE));
        } catch (...) {
            gate->signal(round);
            device.waitIdle();
            throw;
        }
        gate->signal(round);
        device.waitIdle();
        uint64_t ticks[2];
        check(vkGetQueryPoolResults(vk.vkDevice, queries, 0, 2, sizeof(ticks), ticks,
                                    sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (round > 3)
            samples.push_back(double((ticks[1] - ticks[0]) & mask) * period / (1000 * repetitions));
    }
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

void measure(Device& device, std::string_view label, const Program& program,
             std::span<const Argument> inputs, const TensorView& output) {
    Sequence sequence;
    sequence.append(program, inputs, std::array{output});
    std::cout << label << ": " << gpuTime(device, sequence) << " us, "
              << "dispatches=" << program.shaders().size() << '\n';
}

// Time each host call separately from waiting for completion or submitting the recorded frame.
void measureSequence(Device& device) {
    const auto x = input("state", {64});
    const auto delta = parameter("delta");
    const auto update = compile(device, std::array{x, delta}, std::array{x + delta});
    Tensor a(device, x.shape()), b(device, x.shape());
    const std::array<float, 64> initial{};
    a.view().region().buffer->setData(initial.begin(), initial.end());
    Sequence sequence;
    sequence.append(update, std::array<Argument, 2>{a.view(), 1.f}, std::array{b.view()});
    sequence.append(update, std::array<Argument, 2>{b.view(), -1.f}, std::array{a.view()});
    for (uint32_t repeats : {1u, 16u, 64u}) {
        std::vector<double> submitTimes, recordTimes;
        for (unsigned round = 0; round < 41; ++round) {
            const auto start = std::chrono::steady_clock::now();
            auto submission = sequence.submit(device, repeats);
            const auto end = std::chrono::steady_clock::now();
            submission->wait();
            auto* frame = device.drawContext();
            const auto recordStart = std::chrono::steady_clock::now();
            sequence.record(*frame, repeats);
            const auto recordEnd = std::chrono::steady_clock::now();
            frame->submit()->wait();
            if (round >= 10) {
                submitTimes.push_back(std::chrono::duration<double, std::micro>(end - start).count());
                recordTimes.push_back(std::chrono::duration<double, std::micro>(recordEnd - recordStart).count());
            }
        }
        std::ranges::sort(submitTimes);
        std::ranges::sort(recordTimes);
        std::cout << "sequence CPU, repetitions=" << repeats << ", dispatches=" << 2 * repeats
                  << ", submit=" << submitTimes[submitTimes.size() / 2]
                  << " us, frame record=" << recordTimes[recordTimes.size() / 2] << " us\n";
    }
}

void run(Device& device) {
    std::mt19937 rng(42);
    const auto populate = [&](Tensor& tensor) {
        std::vector<float> data(tensor.view().region().byteSize / sizeof(float));
        for (auto& value : data)
            value = std::uniform_real_distribution<float>(-.5f, .5f)(rng);
        tensor.view().region().buffer->setData(data.begin(), data.end());
    };
    for (uint32_t size : {256u, 65536u}) {
        Tensor source(device, {size}), target(device, {size});
        populate(source);
        StreamGraph graph(device);
        auto first = graph.stream({size}, 1), second = graph.stream({size}, 1);
        first.write(graph.input(source.view()) + 1.f);
        second.write(first.read() * 2.f);
        graph.output(second.read() - 3.f, target.view());
        auto sequence = graph.compile();
        std::cout << "stream chain, " << size << " items: " << gpuTime(device, sequence) << " us\n";
    }
    // Hold the input size constant while varying the available output parallelism.
    const auto dynamicInput = input("runtime", {dim("rows"), dim("width")});
    const auto dynamicSum = compile(device, std::array{dynamicInput}, std::array{sum(dynamicInput, 1)});
    const auto measureSum = [&](uint32_t width, bool strided) {
        const uint32_t rows = 65536 / width;
        const Shape shape{rows, width};
        const auto x = input("x", shape);
        const auto program = compile(device, std::array{x}, std::array{sum(x, 1)});
        Tensor values(device, shape), output(device, {rows});
        populate(values);
        const TensorView view(values.view().region(), shape, strided ? Shape{1, rows} : Shape{width, 1});
        const auto label = "sum " + std::to_string(rows) + " x " + std::to_string(width) + (strided ? " transposed" : "");
        measure(device, label, program, std::array<Argument, 1>{view}, output.view());
        Sequence sequence;
        sequence.append(dynamicSum, std::array<Argument, 1>{view}, std::array{output.view()});
        std::cout << label << " runtime axes: " << gpuTime(device, sequence) << " us\n";
    };
    for (uint32_t width : {4u, 64u, 512u, 1024u, 65536u}) measureSum(width, false);
    measureSum(1024, true);
    for (uint32_t rows : {24u, 4096u}) {
        const auto x = input("state", {rows, 32}), weights = input("weights", {32, 32});
        const auto program = compile(device, std::array{x, weights}, std::array{matmul(x, weights)});
        Tensor a(device, x.shape()), b(device, weights.shape()), output(device, {rows, 32});
        populate(a);
        populate(b);
        measure(device, "controller " + std::to_string(rows) + " x 32 x 32", program,
                std::array<Argument, 2>{a.view(), b.view()}, output.view());
    }

    // Both directions of the cloth sample's structural, shear and bend springs.
    constexpr uint32_t side = 41, vertices = side * side;
    std::vector<uint32_t> edges, from, to;
    for (int y = 0; y < int(side); ++y)
        for (int x = 0; x < int(side); ++x)
            for (auto [dx, dy] : std::array<std::array<int, 2>, 6>{{{1,0},{0,1},{1,1},{1,-1},{2,0},{0,2}}}) {
                const int xx = x + dx, yy = y + dy;
                if (xx < 0 || yy < 0 || xx >= int(side) || yy >= int(side))
                    continue;
                const uint32_t a = y * side + x, b = yy * side + xx;
                edges.insert(edges.end(), {a, b, b, a});
                from.insert(from.end(), {a, b});
                to.insert(to.end(), {b, a});
            }
    const uint32_t springs = uint32_t(from.size());
    const auto e = input("edges", {springs, 2}, DType::uint32), f = input("force", {springs, 3});
    Tensor edgesGpu(device, e.shape(), {}, DType::uint32), forces(device, f.shape()), out(device, {vertices, 3});
    edgesGpu.view().region().buffer->setData(edges.begin(), edges.end());
    populate(forces);
    const auto src = constant({springs}, from), dst = constant({springs}, to);
    auto atomic = compile(device, std::array{e, f}, std::array{scatter_sum(select(e, 1, 0), f, vertices)});
    auto fixed = compile(device, std::array{f}, std::array{scatter_sum(src, f, vertices)});
    measure(device, "cloth scatter, runtime topology", atomic,
            std::array<Argument, 2>{edgesGpu.view(), forces.view()}, out.view());
    measure(device, "cloth scatter, fixed topology", fixed, std::array<Argument, 1>{forces.view()}, out.view());

    const auto x = input("position", {vertices, 3}), v = input("velocity", x.shape());
    const auto p = input("properties", {springs, 3});
    Tensor positions(device, x.shape()), velocities(device, v.shape()), props(device, p.shape());
    populate(positions);
    populate(velocities);
    populate(props);
    const auto force = [&](Expr a, Expr b) {
        const auto d = x[b] - x[a], length = norm(d, 1);
        const auto direction = d / unsqueeze(maximum(length, 1e-6f), 1);
        const auto speed = sum((v[b] - v[a]) * direction, 1);
        return direction * unsqueeze((length - select(p, 1, 0)) * select(p, 1, 1) + speed * select(p, 1, 2), 1);
    };
    const auto a = select(e, 1, 0), b = select(e, 1, 1);
    auto fused = compile(device, std::array{x, v, e, p}, std::array{scatter_sum(a, force(a, b), vertices)});
    auto segmented = compile(device, std::array{x, v, p},
                             std::array{scatter_sum(src, materialize(force(src, dst)), vertices)});
    measure(device, "cloth forces, runtime topology", fused,
            std::array<Argument, 4>{positions.view(), velocities.view(), edgesGpu.view(), props.view()}, out.view());
    measure(device, "cloth forces, fixed topology", segmented,
            std::array<Argument, 3>{positions.view(), velocities.view(), props.view()}, out.view());

    constexpr uint32_t contributions = 16384, bins = 8;
    const auto ids = input("bins", {contributions}, DType::uint32), values = input("values", {contributions});
    Tensor indices(device, ids.shape(), {}, ids.dtype()), data(device, values.shape()), totals(device, {bins});
    std::vector<uint32_t> destinations(contributions);
    for (uint32_t i = 0; i < contributions; ++i) destinations[i] = i % bins;
    indices.view().region().buffer->setData(destinations.begin(), destinations.end());
    populate(data);
    const auto histogram = compile(device, std::array{ids, values}, std::array{scatter_sum(ids, values, bins)});
    measure(device, "scatter, 16384 values into 8 runtime bins", histogram,
            std::array<Argument, 2>{indices.view(), data.view()}, totals.view());
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool sequence = argc == 2 && std::string_view(argv[1]) == "--sequence";
        if (argc != 1 && !sequence) throw std::invalid_argument("usage: tensor_benchmark [--sequence]");
        auto device = Device::create(false, sequence);
        std::cout << device->adapter().name << '\n';
        if (sequence) measureSequence(*device);
        else run(*device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
