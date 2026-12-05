// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE

#include <atomic>
#include <cstring>
#include <fstream>
#include <thread>
#include <hotfish/threading.hpp>
#include "tensor_common.hpp"
#include "debug.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined __linux__
#include <sys/sysinfo.h>
#elif defined __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

namespace hf = hotfish;

static double getClockGHz() {
#ifdef _WIN32
    DWORD mhz = 0;
    DWORD bufSize = sizeof(mhz);
    RegGetValueA(HKEY_LOCAL_MACHINE,
                 "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "~MHz",
                 RRF_RT_REG_DWORD, nullptr, &mhz, &bufSize);
    return mhz / 1000.0;
#else
    std::ifstream stream("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
    if (!stream.is_open())
        return 4.0;
    double khz;
    stream >> khz;
    return khz / 1000000.0;
#endif
}

static uint64_t getMemorySizeBytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    return status.ullTotalPhys;
#elif defined(__APPLE__)
    int mib[2] = {CTL_HW, HW_MEMSIZE};
    uint64_t mem;
    size_t len = sizeof(mem);
    sysctl(mib, 2, &mem, &len, nullptr, 0);
    return mem;
#elif defined(__linux__)
    struct sysinfo info;
    sysinfo(&info);
    return uint64_t(info.totalram) * uint64_t(info.mem_unit);
#else
    return 16 << 30;
#endif
}

struct LaunchArgs {
    std::size_t firstIndex;
    std::size_t indexCount;
};

template <typename T>
struct EvalTeop {
    void operator()(LaunchArgs args, TensorAccessor<T> target, TeopArgs<T> expr) {
        Offsets ofs;
        size_t idx = args.firstIndex;
        for (int i = 0; i < target.ndim; ++i) {
            ofs[i] = idx % target.rshape[i];
            idx /= target.rshape[i];
        }

        for (int i = 0; i < args.indexCount; ++i) {
            set(target, ofs, eval_teop(expr, ofs));
            for (int j = 0; j < target.ndim; ++ j) {
                if (++ofs[j] < target.rshape[j]) break;
                ofs[j] = 0;
            }
        }
    }
};

class CpuTensorManager : public TensorManager {
    static constexpr int kernelStride = 8;

#ifndef _WIN32
    hf::WorkerPool wp;
#endif

    struct LaunchTeop {
        CpuTensorManager* self;
        LaunchTeop(CpuTensorManager* self) : self(self) {}
        template <typename T>
        void operator()(HfTensor* t, const HfTensorElementOpsExpr& expr) {
            auto at = accessor<T>(t);
            auto me = mapExpr<T>(expr);
#ifdef _WIN32
            // Wait for the system pool here. A DLL static destructor cannot join
            // persistent workers while Windows holds the loader lock.
            struct Work {
                TensorAccessor<T> target;
                TeopArgs<T> expr;
                std::size_t count;
                std::atomic_size_t next{0};

                void run() {
                    for (auto i = next.fetch_add(kernelStride, std::memory_order_relaxed);
                         i < count; i = next.fetch_add(kernelStride, std::memory_order_relaxed))
                        EvalTeop<T>{}({i, std::min<std::size_t>(kernelStride, count - i)}, target, expr);
                }

                static void CALLBACK callback(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK) {
                    static_cast<Work*>(context)->run();
                }
            } work{at, me, t->numel};
            const auto workers = std::min<std::size_t>(
                std::thread::hardware_concurrency(), work.count / kernelStride);
            if (workers > 1) {
                if (auto task = CreateThreadpoolWork(Work::callback, &work, nullptr)) {
                    for (std::size_t i = 1; i < workers; ++i)
                        SubmitThreadpoolWork(task);
                    work.run();
                    WaitForThreadpoolWorkCallbacks(task, FALSE);
                    CloseThreadpoolWork(task);
                    return;
                }
            }
            work.run();
#else
            auto op = EvalTeop<T>();
            std::size_t i;
            for (i = 0; i + kernelStride <= t->numel; i += kernelStride)
                self->wp.run(op, LaunchArgs{i, kernelStride }, at, me);
            if (i < t->numel) self->wp.run(op, LaunchArgs{i, t->numel - i}, at, me);
#endif
        }
    } launchTeop = {this};

public:
    CpuTensorManager() : TensorManager(HF_DEVICE_CPU, 0) {}

    std::string name() const override { return "CPU"; }

    unsigned int computeScore() const override {
        constexpr double flopsPerCorePerCycle = 16.0;
        double totalFlopsPerCycle = flopsPerCorePerCycle * std::thread::hardware_concurrency();
        double gflops = totalFlopsPerCycle * getClockGHz();
        double memGB = getMemorySizeBytes() / (1024.0*1024.0*1024.0);
        double bwGBs = 50 * memGB / 16;
        double llus = 5;
        return ComputeScore::estimate(gflops, memGB, bwGBs, llus);
    }

    bool allocStorage(HfTensor* t) override {
        if (t->descriptor.layout != HF_DENSE) {
            t->storage = {};
            return true;
        }
        std::size_t total =
            hf_dtype_byte_size(t->descriptor.dtype) *
            ((t->descriptor.ndim == 0)
                ? 1
                : t->descriptor.strides[0] * t->descriptor.shape[0]);
        t->storage.data = std::malloc(total);
        if (!t->storage.data) return false;
        t->storage.deleter_ctx = nullptr;
        t->storage.deleter = [](void*, void* data) { 
            std::free(data); 
        };
        t->storage.byte_offset = 0;
        t->storage.byte_size = total;
        return true;
    }

    void release(HfTensor* t) override {
    }

    void zero(HfTensor* t) override {
        std:memset(t->storage.data, 0, t->storage.byte_size);
    }

    void getData(HfTensor* t, void* data, uint32_t maxBytes) override {
        if (t->descriptor.layout == HF_DENSE) {
            std::size_t copySize = std::min(maxBytes, t->storage.byte_size);
#ifndef _WIN32
            wp.sync();
#endif
            std::memcpy(data, t->storage.data, copySize);
        } else if (t->descriptor.layout == HF_VIEW) {
            const char* src = reinterpret_cast<const char*>(t->storage.data);
            char* dst = reinterpret_cast<char*>(data);
            std::vector<int> indices(t->descriptor.ndim);
            src += t->storage.byte_offset;
            std::size_t elsize = hf_dtype_byte_size(t->descriptor.dtype);
            std::size_t bytes = 0;
#ifndef _WIN32
            wp.sync();
#endif
            for (int k = 0; k < t->numel; ++ k) {
                std::memcpy(dst, src, elsize);
                dst += elsize;
                bytes += elsize;
                if (bytes + elsize > maxBytes) return;
                if (t->descriptor.ndim == 0) return;
                int i = t->descriptor.ndim - 1;
                while (i >= 0) {
                    if (++indices[i] < t->descriptor.shape[i])  {
                        src += elsize * t->descriptor.strides[i];
                        break;
                    } else {
                        indices[i] = 0;
                        src -= elsize * t->descriptor.strides[i] * (t->descriptor.shape[i] - 1);
                        --i;
                    }
                }
            }
        } else {
            throw std::logic_error("not implemented");
        }
    }

    void setData(HfTensor* t, const void* data) override {
        if (t->descriptor.layout != HF_DENSE)
            throw std::logic_error("not implemented");
        std::memcpy(t->storage.data, data, t->storage.byte_size);
    }

    void teop(HfTensor* t, const HfTensorElementOpsExpr& expr) override {
        dispatch(t->descriptor.dtype, launchTeop, t, expr);
    }
};

HOTFISH_LOCAL TensorManagerPtr createTensorCpuManager() {
    return std::make_unique<CpuTensorManager>();
}
