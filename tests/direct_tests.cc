// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <hotfish/hotfish.hpp>

#include "ut.hpp"
#include "../hotfish/mipmap.hpp"

namespace {

using hotfish::cuda_mapped_semaphore_t;
using hotfish::cuda_stream_t;

// Records the arrays passed to the protected CUDA queue entry points.
class RecordingCudaDevice final : public hotfish::CudaDevice {
public:
    struct Call {
        bool signal;
        cuda_stream_t stream;
        std::vector<cuda_mapped_semaphore_t> semaphores;
        std::vector<uint64_t> values;
    };
    std::vector<Call> calls;

    int deviceIndex() const override { return 0; }
    std::pair<int, int> computeCapability() const override { return {0, 0}; }
    void* mapBuffer(hotfish::Buffer*) override { return nullptr; }
    cuda_mapped_semaphore_t mapSemaphore(hotfish::Semaphore*) override { return nullptr; }
    void deviceSynchronize() override {}

protected:
    void record(bool signal, cuda_stream_t stream, cuda_mapped_semaphore_t* semaphores,
                uint64_t* values, size_t count) {
        // Use the iterator constructors: braces would build a list of the two pointers.
        calls.push_back({signal, stream, std::vector<cuda_mapped_semaphore_t>(semaphores, semaphores + count),
                         std::vector<uint64_t>(values, values + count)});
    }
    void queueSignal(cuda_stream_t stream, cuda_mapped_semaphore_t* semaphores,
                     uint64_t* values, size_t count) override {
        record(true, stream, semaphores, values, count);
    }
    void queueWait(cuda_stream_t stream, cuda_mapped_semaphore_t* semaphores,
                   uint64_t* values, size_t count) override {
        record(false, stream, semaphores, values, count);
    }
};

struct SemaphoreHandoff {
    cuda_mapped_semaphore_t signalSemaphore;
    uint64_t signalValue;
    cuda_mapped_semaphore_t waitSemaphore;
    uint64_t waitValue;
};

void testImageFormatSizes() {
    using namespace boost::ut;
    using hotfish::ImageFormat;
    using hotfish::imageFormatBytesPerPixel;

    expect(eq(imageFormatBytesPerPixel(ImageFormat::R8), 1u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::R8_sRGB), 1u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::BGRA32), 4u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::BGRA32_sRGB), 4u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::RGBA32), 4u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::RGBA32_sRGB), 4u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::D32_Float), 4u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::E5BGR9), 4u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::RGBA_Float16), 8u));
    expect(eq(imageFormatBytesPerPixel(ImageFormat::RGBA_Float32), 16u));
}

void testCudaQueueRanges() {
    using namespace boost::ut;

    RecordingCudaDevice recorder;
    hotfish::CudaDevice& cuda = recorder;  // The protected overrides hide the public overloads.
    int a = 0, b = 0, c = 0, d = 0;
    const std::vector<cuda_mapped_semaphore_t> semaphores{&a, &b};
    const auto stream = reinterpret_cast<cuda_stream_t>(0x1234);

    cuda.queueSignal(semaphores.begin(), semaphores.end(), uint64_t{7}, stream);
    cuda.queueWait(semaphores.begin(), semaphores.end(), uint64_t{0}, stream);
    const std::array handoffs{SemaphoreHandoff{&a, 3, &c, 11}, SemaphoreHandoff{&b, 4, &d, 12}};
    cuda.queueSignal(handoffs.begin(), handoffs.end(), stream);
    cuda.queueWait(handoffs.begin(), handoffs.end(), stream);

    expect(eq(recorder.calls.size(), size_t{4})) << "unexpected number of CUDA queue calls" << fatal;
    const auto& signalAll = recorder.calls[0];
    const auto& waitAll = recorder.calls[1];
    const auto& signalEach = recorder.calls[2];
    const auto& waitEach = recorder.calls[3];
    expect(signalAll.signal && signalAll.stream == stream);
    expect(signalAll.semaphores == semaphores) << "shared-value signal used the wrong semaphores";
    expect(signalAll.values == std::vector<uint64_t>{7, 7}) << "shared-value signal used the wrong values";
    expect(!waitAll.signal && waitAll.stream == stream);
    expect(waitAll.semaphores == semaphores) << "shared-value wait used the wrong semaphores";
    expect(waitAll.values == std::vector<uint64_t>{0, 0}) << "shared-value wait used the wrong values";
    expect(signalEach.signal) << "per-entry signal was not queued as a signal";
    expect(signalEach.semaphores == std::vector<cuda_mapped_semaphore_t>{&a, &b});
    expect(signalEach.values == std::vector<uint64_t>{3, 4});
    expect(!waitEach.signal) << "per-entry wait was queued as a signal";
    expect(waitEach.semaphores == std::vector<cuda_mapped_semaphore_t>{&c, &d});
    expect(waitEach.values == std::vector<uint64_t>{11, 12});
}

void testSemaphoreRangeWaits(hotfish::Device& device) {
    using namespace boost::ut;
    using namespace std::chrono_literals;

    auto group = device.addResourceGroup();
    std::array semaphores{group->createSemaphore(0), group->createSemaphore(0)};

    // A zero target is already satisfied and must not pass an empty value array to Vulkan.
    hotfish::Semaphore::wait(semaphores.begin(), semaphores.end(), 0);
    hotfish::Semaphore::waitAny(semaphores.begin(), semaphores.end(), 0);

    // Raise both semaphores in two steps. A wait for 5 must not return at the intermediate value.
    std::thread signaller([&] {
        semaphores[0]->signal(2);
        semaphores[1]->signal(2);
        std::this_thread::sleep_for(200ms);
        semaphores[0]->signal(5);
        semaphores[1]->signal(5);
    });
    hotfish::Semaphore::wait(semaphores.begin(), semaphores.end(), 5);
    const std::array reached{semaphores[0]->value(), semaphores[1]->value()};
    signaller.join();
    expect(reached[0] >= 5 && reached[1] >= 5) << "wait returned before every semaphore reached the target";

    std::array pending{group->createSemaphore(0), group->createSemaphore(0)};
    std::thread anySignaller([&] {
        pending[0]->signal(2);
        std::this_thread::sleep_for(200ms);
        pending[1]->signal(5);
    });
    hotfish::Semaphore::waitAny(pending.begin(), pending.end(), 5);
    const auto reachedAny = pending[1]->value();
    anySignaller.join();
    expect(reachedAny >= 5) << "waitAny returned before any semaphore reached the target";
}

void testSingleChannelImageUpload(hotfish::Device& device) {
    using namespace boost::ut;

    // The upload reads width * height bytes for R8, not eight bytes per pixel.
    constexpr uint32_t width = 16, height = 8;
    std::vector<char> pixels(width * height, 0x40);
    auto group = device.addResourceGroup();
    for (auto format : {hotfish::ImageFormat::R8, hotfish::ImageFormat::R8_sRGB}) {
        const hotfish::ImageDescriptor descriptor{format, width, height, 1, 1, 1, false};
        hotfish::Image* image;
        try {
            image = group->loadImage(descriptor, pixels.data());
        } catch (const hotfish::configuration_error& error) {
            if (format != hotfish::ImageFormat::R8_sRGB ||
                std::string_view(error.what()).find("VK_ERROR_FORMAT_NOT_SUPPORTED") == std::string_view::npos)
                throw;
            // Single-channel sRGB is optional and must be rejected before any Vulkan validation error.
            continue;
        }
        expect(image != nullptr) << "loading a single-channel image returned no image" << fatal;
        expect(eq(image->width(), int(width)));
        expect(eq(image->height(), int(height)));
    }
}

}  // namespace

int main() {
    using namespace boost::ut;

    "odd_mipmap_footprints_and_linear_light"_test = [] {
        std::array<uint8_t, 15> pixels{};
        for (int i = 2; i < 15; i += 5) pixels[i] = 255;
        uint8_t half[2], last;
        hotfish::detail::downsample(pixels.data(), half, 5, 3, 1, false);
        hotfish::detail::downsample(half, &last, 2, 1, 1, false);
        expect(half[0] == 51 && half[1] == 51 && last == 51);
        uint8_t bw[] = {0,0,0,0,255,255,255,255}, grey[4];
        hotfish::detail::downsample(bw, grey, 2, 1, 4, true);
        expect(grey[0] == 188 && grey[1] == 188 && grey[2] == 188 && grey[3] == 128);
    };
    "image_format_sizes"_test = testImageFormatSizes;
    "cuda_queue_ranges"_test = testCudaQueueRanges;

    std::unique_ptr<hotfish::Device> device;
    try {
        device = hotfish::Device::create(true, true);
    } catch (const hotfish::feature_not_available& error) {
        std::cout << "Skipping the Vulkan direct tests because " << error.what() << '\n';
        return 77;
    }
    "frame_profiles_survive_retirement"_test = [&] {
        auto* target = device->allocateImage(16, 16, hotfish::ImageFormat::RGBA_Float32);
        auto* pass = device->addRenderPass(target);
        auto* clear = pass->addSubpass();
        clear->clearColor({0.f, 0.f, 1.f, 1.f});
        clear->profileLabel = "clear";
        hotfish::DrawScope frame(device.get());
        frame->renderPass(pass);
        const bool gpu = frame->enableProfiling();
        auto first = frame.submit();
        first->wait();
        // Reuse frame slots and collect the completed submission before reading its profile.
        for (int i = 0; i < 4; ++i) {
            hotfish::DrawScope next(device.get());
            next->renderPass(pass);
            auto plain = next.submit();
            expect(!plain->profile().has_value());
        }
        auto profile = first->profile().value();
        expect(profile.cpuSubmitMilliseconds >= 0);
        expect(profile.gpuMilliseconds.has_value() == gpu);
        expect(profile.passes.size() == size_t(gpu));
        if (gpu) {
            expect(profile.passes.at(0).label == "clear");
            expect(profile.passes[0].gpuMilliseconds == *profile.gpuMilliseconds);
            expect(first->profile()->gpuMilliseconds == profile.gpuMilliseconds);
        }
        hotfish::DrawScope empty(device.get());
        empty->enableProfiling();
        auto zero = empty.submit()->profile().value();
        expect(zero.passes.empty() && zero.gpuMilliseconds.value_or(0) == 0);
    };
    "semaphore_range_waits"_test = [&] { testSemaphoreRangeWaits(*device); };
    "generated_mip_chain"_test = [&] {
        std::array<char, 5*3*4> pixels{};
        auto image = device->loadImage({hotfish::ImageFormat::RGBA32_sRGB, 5, 3, 1, 1, 0, false}, pixels.data());
        expect(image->mipLevels() == 3u);
    };
    "single_channel_image_upload"_test = [&] { testSingleChannelImageUpload(*device); };
}
