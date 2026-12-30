// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "video.hpp"
#include "video_codecs.h"

#include <condition_variable>
#include <fstream>
#include <semaphore>
#include <thread>

extern "C" {
extern uint8_t video_comp_spv_data[];
extern unsigned video_comp_spv_size;
}

void IVulkanDevice::closeRecorders() noexcept {
    for (auto& weak : recorders)
        if (auto recorder = weak.lock()) {
            try { recorder->close(); } catch (...) {}
        }
    recorders.clear();
}

namespace hotfish {
namespace {
// H264E calls this hook once per frame. Run one slice on the caller and
// the others on persistent workers. Return only after all slices finish.
struct Worker {
    std::binary_semaphore start{0}, done{0};
    void (*job)(void*) = nullptr;
    void* data = nullptr;
    std::thread thread{[this] {
        for (;;) {
            start.acquire();
            if (!job) return;
            job(data);
            done.release();
        }
    }};

    ~Worker() {
        job = nullptr;
        start.release();
        thread.join();
    }
};

void runSlices(void* token, void (*job)(void*), void* data[], int count) {
    auto* workers = static_cast<Worker*>(token);
    for (int i = 0; i < count - 1; ++i) {
        workers[i].job = job;
        workers[i].data = data[i];
        workers[i].start.release();
    }
    job(data[count - 1]);
    for (int i = 0; i < count - 1; ++i) workers[i].done.acquire();
}

void check(int status) {
    if (status) throw std::runtime_error("minih264 status " + std::to_string(status));
}

// Keep all SIMD plane starts aligned, including for sizes like 1366x768.
struct Aligned {
    std::vector<unsigned char> bytes;
    explicit Aligned(size_t size) : bytes(size + 63) {}
    unsigned char* data() {
        void* p = bytes.data();
        auto space = bytes.size();
        return static_cast<unsigned char*>(std::align(64, space - 63, p, space));
    }
};

struct Software final : video::Encoder {
    Aligned input, persistent{0}, scratch{0};
    H264E_io_yuv_t planes;
    H264E_run_param_t options{};
    std::unique_ptr<Worker[]> workers;

    Software(VkExtent2D size, VkExtent2D padded, VideoSettings settings)
        : input(padded.width * padded.height * 3 / 2) {
        int stride = int(padded.width);
        size_t pixels = stride * padded.height;
        auto y = input.data();
        planes = {{y, y + pixels, y + pixels + pixels/4}, {stride, stride/2, stride/2}};
        H264E_create_param_t config{};
        config.width = size.width;
        config.height = size.height;
        config.const_input_flag = 1;
        config.gop = config.fps = settings.fps;
        config.target_kbps = (settings.bitrate + 999) / 1000;
        config.fixed_timing = settings.timing == VideoTiming::fixed;
        config.enableNEON = 1;
        config.vbv_size_bytes = settings.bitrate / 4;
        if (padded.height >= 64) {
            workers = std::make_unique<Worker[]>(H264E_MAX_THREADS - 1);
            config.max_threads = H264E_MAX_THREADS;
            config.run_func_in_thread = runSlices;
            config.token = workers.get();
        }
        int ps, ss;
        check(H264E_sizeof(&config, &ps, &ss));
        persistent = Aligned(ps);
        scratch = Aligned(ss);
        check(H264E_init(reinterpret_cast<H264E_persist_t*>(persistent.data()), &config));
        options.encode_speed = 5;
        options.desired_frame_bytes = settings.bitrate / 8 / settings.fps;
        options.qp_min = 10;
        options.qp_max = 50;
    }

    std::vector<uint8_t> encode(IBuffer& buffer, ISemaphore& ready, uint64_t sequence) override {
        ready.wait(sequence);
        buffer.getData(0, reinterpret_cast<char*>(input.data()), buffer.size());
        unsigned char* packet;
        int bytes;
        check(H264E_encode(reinterpret_cast<H264E_persist_t*>(persistent.data()),
                           reinterpret_cast<H264E_scratch_t*>(scratch.data()), &options, &planes, &packet, &bytes));
        return {packet, packet + bytes};
    }
};

class Movie {
    std::ofstream file;
    MP4E_mux_t* mux = nullptr;
    int track = -1;
    bool sps = false, pps = false;

    static int write(int64_t offset, const void* data, size_t bytes, void* token) noexcept {
        auto& out = static_cast<Movie*>(token)->file;
        out.seekp(offset);
        out.write(static_cast<const char*>(data), bytes);
        return out ? 0 : -1;
    }

    static void verify(int status) {
        if (status != MP4E_STATUS_OK) throw std::runtime_error("failed to write MP4 video");
    }

public:
    ~Movie() { if (mux) MP4E_close(mux); }
    void open(const std::filesystem::path& path, VkExtent2D size, uint32_t fps) {
        file.open(path, std::ios::binary);
        if (!file || !(mux = MP4E_open(0, 0, this, write)))
            throw std::runtime_error("cannot open MP4 output file");
        MP4E_track_t info{};
        info.track_media_kind = e_video;
        std::memcpy(info.language, "und", 4);
        info.object_type_indication = MP4_OBJECT_TYPE_AVC;
        info.time_scale = fps;
        info.default_duration = 1;
        info.u.v = {int(size.width), int(size.height)};
        track = MP4E_add_track(mux, &info);
        if (track < 0) throw std::runtime_error("cannot create MP4 video track");
    }

    // Both encoders emit Annex B. avcC owns parameter sets and each MP4 sample
    // must include all the length-prefixed slices belonging to one picture.
    void put(std::span<const uint8_t> packet, uint32_t duration) {
        std::vector<uint8_t> sample;
        bool key = false, picture = false;
        constexpr uint8_t prefix[] = {0, 0, 1};
        while (!packet.empty()) {
            auto start = std::ranges::search(packet, prefix).end();
            packet = {start, packet.end()};
            auto next = std::ranges::search(packet, prefix).begin();
            auto end = next;
            while (end != start && end[-1] == 0) --end;
            packet = {next, packet.end()};
            if (end == start) continue;
            int type = *start & 31, len = int(end - start);
            if (type == 7) {
                if (!sps) verify(MP4E_set_sps(mux, track, &*start, len));
                sps = true;
            } else if (type == 8) {
                if (!pps) verify(MP4E_set_pps(mux, track, &*start, len));
                pps = true;
            } else {
                key |= type == 5;
                picture |= type == 5 || type == 1;
                for (int shift : {24, 16, 8, 0}) sample.push_back(uint8_t(len >> shift));
                sample.insert(sample.end(), start, end);
            }
        }
        if (!sps || !pps || !picture) throw std::runtime_error("incomplete H.264 access unit");
        verify(MP4E_put_sample(mux, track, sample.data(), int(sample.size()), duration,
                               key ? MP4E_SAMPLE_RANDOM_ACCESS : MP4E_SAMPLE_DEFAULT));
    }

    void close() {
        if (!mux) return;
        int status = MP4E_close(std::exchange(mux, nullptr));
        file.close();
        verify(status);
        if (!file) throw std::runtime_error("failed to finalize MP4 file");
    }
};

struct Conversion {
    VkExtent2D source, visible, padded;
    uint32_t format, nv12;
};
using Clock = std::chrono::steady_clock;
} // namespace

struct VideoRecorder::Impl final : WindowCapture, std::enable_shared_from_this<Impl> {
    IVulkanDevice& gpu;
    std::filesystem::path path;
    VideoSettings settings;
    VideoEncoder selected;
    std::string fallback;
    std::unique_ptr<ResourceGroup> resources, inputResources;
    std::unique_ptr<video::Encoder> codec;
    ComputePipeline* convert = nullptr;
    ISemaphore* ready = nullptr;
    Buffer* input = nullptr;
    VkExtent2D visible{}, padded{};
    Movie movie;

    struct Slot { IBuffer* buffer; uint64_t tick; };
    std::array<Slot, 3> slots{};
    std::mutex mutex;
    std::condition_variable changed;
    std::thread worker;
    uint64_t submitted = 0, consumed = 0, lastTick = 0, endTick = 0;
    Clock::time_point start;
    std::exception_ptr error;
    bool stopping = false;
    std::weak_ptr<int> pending;

    Impl(Device& device, const std::filesystem::path& path, VideoSettings settings)
        : gpu(dynamic_cast<IVulkanDevice&>(device)), path(path), settings(settings), selected(settings.encoder) {
        if (dynamic_cast<IResourceOwner&>(device).disposed()) throw std::logic_error("video device closed");
        if (!gpu.supportsGraphics() || !gpu.supportsCompute())
            throw std::invalid_argument("video capture requires a graphics and compute device");
        if (path.empty() || !settings.fps || settings.fps > 120 ||
            settings.bitrate < 100000 || settings.bitrate > 50000000)
            throw std::invalid_argument("expected a video path, 1-120 fps and 100000-50000000 bits/s");
        if (!gpu.videoQueue && selected == VideoEncoder::vulkan)
            throw std::runtime_error("Vulkan Video H.264 encode queue unavailable");
    }

    void initialize(VkExtent2D source) {
        visible = {(source.width + 1) & ~1u, (source.height + 1) & ~1u};
        padded = {(visible.width + 15) & ~15u, (visible.height + 15) & ~15u};
        const uint32_t blocks = padded.width * padded.height / 256;
        if (blocks > 36864 || blocks * settings.fps > 2073600)
            throw std::invalid_argument("video exceeds H.264 level 5.2");
        auto allocateSlots = [&](BufferUsageFlag access) {
            resources = gpu.publicDevice()->addResourceGroup();
            auto usage = BufferUsageFlag::Storage | BufferUsageFlag::Writable | access;
            for (auto& slot : slots)
                slot.buffer = static_cast<IBuffer*>(resources->allocateBuffer(padded.width * padded.height * 3 / 2, usage));
        };
        if (settings.encoder != VideoEncoder::software) {
            try {
                codec = video::vulkan(gpu, visible, settings);
                allocateSlots(videoSource);
                codec->prepare(*slots[0].buffer);
                selected = VideoEncoder::vulkan;
            } catch (const std::runtime_error& e) {
                if (settings.encoder == VideoEncoder::vulkan) throw;
                codec.reset();
                fallback = e.what();
            }
        }
        if (!codec) {
            codec = std::make_unique<Software>(visible, padded, settings);
            allocateSlots(BufferUsageFlag::Shared);
            selected = VideoEncoder::software;
        }
        ready = static_cast<ISemaphore*>(resources->createSemaphore());
        convert = resources->addComputePipeline(Shader(video_comp_spv_data, video_comp_spv_size), 2, sizeof(Conversion));
    }

    uint64_t elapsedTicks() const {
        return uint64_t(std::chrono::duration<double>(Clock::now() - start).count() * settings.fps);
    }

    void run() {
        try {
            std::vector<uint8_t> previous;
            uint64_t previousTick = 0;
            for (;;) {
                std::unique_lock lock(mutex);
                changed.wait(lock, [this] { return stopping || submitted > consumed; });
                if (submitted == consumed) break;
                auto slot = slots[consumed % slots.size()];
                auto sequence = consumed + 1;
                lock.unlock();
                auto packet = codec->encode(*slot.buffer, *ready, sequence);
                if (settings.timing == VideoTiming::fixed)
                    movie.put(packet, 1);
                else {
                    if (!previous.empty()) movie.put(previous, uint32_t(slot.tick - previousTick));
                    previous = std::move(packet);
                    previousTick = slot.tick;
                }
                lock.lock();
                ++consumed;
                changed.notify_all();
            }
            if (!previous.empty()) movie.put(previous, uint32_t(endTick - previousTick));
        } catch (...) {
            std::lock_guard lock(mutex);
            error = std::current_exception();
            changed.notify_all();
        }
    }

    void captureWindow(IDrawContext& frame, ISwapchain& chain) override {
        if (!chain.transferable) throw std::runtime_error("surface cannot transfer window frames, use an offscreen target");
        capture(frame, nullptr, chain.vkExtent(), chain.vkImageFormat());
    }

    void capture(IDrawContext& frame, Image* image, VkExtent2D source, VkFormat format) {
        uint32_t type;
        switch (format) {
            case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_R8G8B8A8_UNORM: type = 0; break;
            case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: type = 1; break;
            case VK_FORMAT_R32G32B32A32_SFLOAT: type = 2; break;
            default: throw std::invalid_argument("video requires RGBA8, BGRA8 or RGBA float32");
        }
        if (!source.width || !source.height || source.width > 4096 || source.height > 4096)
            throw std::invalid_argument("video source dimensions must be between 1 and 4096");
        std::unique_lock lock(mutex);
        if (stopping) throw std::logic_error("video recorder closed");
        if (!pending.expired()) throw std::logic_error("submit the previous video capture first");
        if (error) std::rethrow_exception(error);
        if (!codec) {
            try { initialize(source); }
            catch (...) {
                error = std::current_exception();
                throw;
            }
        }
        uint64_t tick = submitted;
        if (settings.timing == VideoTiming::realtime) {
            if (!submitted) start = Clock::now();
            tick = elapsedTicks();
            if ((submitted && tick <= lastTick) || submitted - consumed == slots.size()) return;
        } else {
            changed.wait(lock, [this] { return error || submitted - consumed < slots.size(); });
            if (error) std::rethrow_exception(error);
        }
        const auto bytes = size_t(source.width) * source.height * (type == 2 ? 16 : 4);
        if (bytes > gpu.vkDeviceProperties()->limits.maxStorageBufferRange)
            throw std::invalid_argument("video source exceeds the device storage buffer limit");
        if (!input || input->size() < bytes) {
            // Retain only the latest allocation as the window grows. In-flight
            // frames already retain the input group they recorded against.
            auto group = gpu.publicDevice()->addResourceGroup();
            input = group->allocateBuffer(bytes, BufferUsageFlag::Storage | BufferUsageFlag::Writable);
            inputResources = std::move(group);
        }
        auto output = slots[submitted % slots.size()].buffer;
        frame.copyVideo(image, *input, source);
        if (!worker.joinable()) {
            try {
                movie.open(path, visible, settings.fps);
                worker = std::thread([this] { run(); });
            } catch (...) {
                error = std::current_exception();
                throw;
            }
        }
        Conversion params{source, visible, padded, type, selected == VideoEncoder::vulkan};
        const ComputeBinding bindings[] = {{{input, 0, bytes}, ComputeAccess::read},
                                           {{output, 0, output->size()}, ComputeAccess::write}};
        frame.dispatch({convert, bindings, std::as_bytes(std::span(&params, 1)),
                        {(padded.width + 63)/64, padded.height/16, 1}});
        frame.signal(ready, submitted + 1);
        // The frame owns the token. Abandoning it cancels the reservation without
        // ever waiting on a semaphore value that the GPU won't signal.
        auto token = std::make_shared<int>();
        pending = token;
        frame.onSubmitted([this, tick, token, weak = weak_from_this()] {
            auto alive = weak.lock();
            if (!alive) return;
            std::lock_guard lock(mutex);
            if (stopping) return;
            slots[submitted % slots.size()].tick = lastTick = tick;
            ++submitted;
            pending.reset();
            changed.notify_all();
        });
    }

    void close() override {
        {
            std::lock_guard lock(mutex);
            if (stopping) return;
            if (submitted && settings.timing == VideoTiming::realtime)
                endTick = std::max(lastTick + 1, elapsedTicks());
            stopping = true;
            changed.notify_all();
        }
        if (gpu.windowCapture.lock().get() == this) gpu.windowCapture.reset();
        if (!worker.joinable()) error = {}; // Initialization failures were already reported to capture().
        if (worker.joinable()) worker.join();
        codec.reset();
        inputResources.reset();
        resources.reset();
        try { movie.close(); } catch (...) { if (!error) error = std::current_exception(); }
        if (error) std::rethrow_exception(error);
    }
};

VideoRecorder::VideoRecorder(Device& device, const std::filesystem::path& path, VideoSettings settings)
    : impl(std::make_shared<Impl>(device, path, settings)) {
    auto& recorders = impl->gpu.recorders;
    std::erase_if(recorders, [](auto& item) { return item.expired(); });
    recorders.push_back(impl);
}
VideoRecorder::~VideoRecorder() {
    try { close(); } catch (...) {}
}
void VideoRecorder::close() { impl->close(); }
VideoEncoder VideoRecorder::encoder() const { return impl->selected; }
std::string VideoRecorder::fallbackReason() const { return impl->fallback; }
uint64_t VideoRecorder::frameCount() const {
    std::lock_guard lock(impl->mutex);
    return impl->submitted;
}
void VideoRecorder::capture(DrawContext& frame, Image& image) {
    auto* source = dynamic_cast<IVulkanImage*>(&image);
    if (!source || !source->renderTarget || source->viewType() != VK_IMAGE_VIEW_TYPE_2D)
        throw std::invalid_argument("video capture requires a 2D render target");
    impl->capture(dynamic_cast<IDrawContext&>(frame), &image,
                  {uint32_t(image.width()), uint32_t(image.height())}, source->format());
}

std::unique_ptr<VideoRecorder> Window::recordVideo(const std::filesystem::path& path, VideoSettings settings) {
    auto& gpu = dynamic_cast<IVulkanWindow&>(*this);
    if (!gpu.windowCapture.expired()) throw std::logic_error("window is already recording");
    auto recorder = std::make_unique<VideoRecorder>(*this, path, settings);
    gpu.windowCapture = recorder->impl;
    return recorder;
}
} // namespace hotfish
