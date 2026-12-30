// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "minih264e.h"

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

void readPlane(std::istream& input, unsigned char* plane, int stride, int rows, int width, int height) {
    for (int y = 0; y < height; ++y) {
        input.read(reinterpret_cast<char*>(plane), width);
        std::fill(plane + width, plane + stride, plane[width - 1]);
        plane += stride;
    }
    for (int y = height; y < rows; ++y, plane += stride)
        std::copy_n(plane - stride, stride, plane);
}

int number(std::string_view text) {
    int value;
    const auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("expected an integer");
    return value;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 9)
        throw std::invalid_argument("encode input.yuv output.h264 width height fps threads speed <qp|kbps followed by k>");
    const int w = number(argv[3]), h = number(argv[4]), fps = number(argv[5]);
    const int threads = number(argv[6]), speed = number(argv[7]);
    std::string_view quality(argv[8]);
    const bool rateControl = quality.ends_with('k');
    if (rateControl) quality.remove_suffix(1);
    const int value = number(quality);
    if (w < 16 || h < 16 || w > 3840 || h > 2160 || ((w | h) & 1) || fps < 1 || fps > 120 ||
        threads < 1 || threads > H264E_MAX_THREADS || threads > (h+15)/16 ||
        speed < 0 || speed > 10 || (rateControl ? value < 100 || value > 50000 : value < 10 || value > 51))
        throw std::invalid_argument("expected even dimensions, 1-120 fps, 1-4 threads, speed 0-10, QP 10-51 or 100k-50000k");

    const auto inputBytes = std::filesystem::file_size(argv[1]);
    if (!inputBytes || inputBytes % (w*h*3/2)) throw std::invalid_argument("expected complete I420 frames");
    if (std::filesystem::exists(argv[2]) && std::filesystem::equivalent(argv[1], argv[2]))
        throw std::invalid_argument("choose a different output file");
    const int stride = (w+15) & ~15, rows = (h+15) & ~15, ySize = stride * rows;
    Aligned image(ySize * 3 / 2);
    auto* y = image.data();
    H264E_io_yuv_t planes{{y, y + ySize, y + ySize + ySize/4}, {stride, stride/2, stride/2}};
    auto workers = std::make_unique<Worker[]>(threads - 1);
    H264E_create_param_t config{};
    config.width = w;
    config.height = h;
    config.const_input_flag = 1;
    config.gop = fps;
    config.enableNEON = 1;
    if (rateControl) config.vbv_size_bytes = value * 1000 / 8 * 2; // Two seconds, as in upstream's example.
    config.max_threads = threads == 1 ? 0 : threads;
    config.run_func_in_thread = runSlices;
    config.token = workers.get();
    int persistentSize, scratchSize;
    check(H264E_sizeof(&config, &persistentSize, &scratchSize));
    Aligned persistent(persistentSize), scratch(scratchSize);
    auto* encoder = reinterpret_cast<H264E_persist_t*>(persistent.data());
    auto* work = reinterpret_cast<H264E_scratch_t*>(scratch.data());
    check(H264E_init(encoder, &config));
    H264E_run_param_t options{};
    options.encode_speed = speed;
    if (rateControl) {
        options.desired_frame_bytes = value * 1000 / 8 / fps;
        options.qp_min = 10;
        options.qp_max = 50;
    } else {
        options.qp_min = options.qp_max = value;
    }

    std::ifstream input(argv[1], std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    std::ofstream output(argv[2], std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<double> ms;
    int64_t total = 0;
    while (input.peek() != std::char_traits<char>::eof()) {
        readPlane(input, planes.yuv[0], stride, rows, w, h);
        for (int i = 1; i <= 2; ++i)
            readPlane(input, planes.yuv[i], stride/2, rows/2, w/2, h/2);
        unsigned char* packet = nullptr;
        int size = 0;
        const auto start = std::chrono::steady_clock::now();
        check(H264E_encode(encoder, work, &options, &planes, &packet, &size));
        const auto elapsed = std::chrono::steady_clock::now() - start;
        ms.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        if (!packet || size <= 0) throw std::runtime_error("empty encoded frame");
        output.write(reinterpret_cast<const char*>(packet), size);
        total += size;
    }
    output.close();
    if (ms.empty()) throw std::runtime_error("empty input");
    std::sort(ms.begin(), ms.end());
    const auto mean = std::accumulate(ms.begin(), ms.end(), 0.) / ms.size();
    std::cout << "frames=" << ms.size() << " bytes=" << total << " Mbps=" << total*8e-6*fps/ms.size()
              << " encoder_MiB=" << (persistentSize + scratchSize)/1048576.
              << " fps=" << 1000./mean << " mean_ms=" << mean
              << " p95_ms=" << ms[(95*ms.size()-1)/100] << " max_ms=" << ms.back() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
