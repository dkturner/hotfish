// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <deque>
#include <unordered_map>
#include <stdexcept>
#include <type_traits>

#include "tensor_common.hpp"

struct CudaArchInfo {
    int smMajor;
    int smMinor;
    int coresPerSM;
};

static int cudaCoresPerSM(int major, int minor)
{
    // Source: NVIDIA docs and common tables
    // Fallbacks are slightly conservative.
    switch (major) {
        case 9: return 128; // Hopper, Ada (compute 9.x, roughly)
        case 8: return 64;  // Ampere
        case 7: return 64;  // Volta / Turing
        case 6: return 64;  // Pascal
        case 5: return 128; // Maxwell
        case 3: return 192; // Kepler
        default: return 64;
    }
}

static double estimateCudaMemBandwidthGBs(const cudaDeviceProp& p)
{
    // memoryClockRate is in kHz, memoryBusWidth in bits
    // GDDR is double data rate, so:
    // BW (bytes/s) = 2 * clock(Hz) * busWidth(bits)/8
    const double memClockHz   = static_cast<double>(p.memoryClockRate) * 1000.0;
    const double busWidthBits = static_cast<double>(p.memoryBusWidth);
    const double bytesPerSec  = 2.0 * memClockHz * (busWidthBits / 8.0);
    const double gbPerSec     = bytesPerSec / 1e9; // GB/s (decimal)

    return gbPerSec;
}

template<typename Data>
static __global__ void compact(Data* __restrict__ dst, TensorAccessor<Data> src) {
    const size_t stride = gridDim.x * blockDim.x;

    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < src.numel; tid += stride) {
        uint32_t ofs = 0;
        size_t idx = tid;
        for (int i = 0; i < src.ndim; ++ i) {
            ofs += (idx % src.rshape[i]) * src.rstrides[i];
            idx /= src.rshape[i];
        }
        dst[tid] = src.data[ofs];
    }
}

template <typename Data>
static __global__ void eval_teop(TensorAccessor<Data> target, TeopArgs<Data> expr) {
    const size_t stride = gridDim.x * blockDim.x;
    Offsets ofs;

    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < target.numel; tid += stride) {
        size_t idx = tid;
        for (int i = 0; i < target.ndim; ++i) {
            ofs[i] = idx % target.rshape[i];
            idx /= target.rshape[i];
        }
        set(target, ofs, eval_teop(expr, ofs));
    }
}

template <typename T>
class TensorMetadataCache {
    static constexpr size_t slabElements = (1 << 20) / sizeof(T);
    static constexpr size_t slabSize = slabElements * sizeof(T);

    std::vector<T*> slabs;
    std::deque<std::pair<int, int>> av;
    std::unordered_map<HfTensor*, std::pair<int, int>> lu;

    void addSlab() {
        T* data;
        if (cudaMalloc(&data, slabSize) != cudaSuccess)
            throw std::runtime_error("unable to allocate slab for tensor metadata cache");
        int s = slabs.size();
        slabs.push_back(data);
        for (int i = 0; i < slabElements; ++ i)
            av.push_back({s, i});
    }

public:
    ~TensorMetadataCache() {
        for (auto ptr : slabs)
            cudaFree(ptr);
    }

    template <typename Functor>
    T* get(HfTensor* t, Functor&& f) {
        auto it = lu.find(t);
        if (it != lu.end()) return slabs[it->second.first] + it->second.second;
        T data = std::forward<Functor>(f)(t);
        if (av.size() == 0) addSlab();
        auto loc = av.front();
        av.pop_front();
        cudaMemcpy(slabs[loc.first] + loc.second, &data, sizeof(T), cudaMemcpyHostToDevice);
        lu.emplace(t, loc);
        return slabs[loc.first] + loc.second;
    }

    void clear(HfTensor* t) {
        auto it = lu.find(t);
        if (it != lu.end()) {
            av.push_back(it->second);
            lu.erase(it);
        }
    }
};

class CudaTensorManager : public TensorManager {
    cudaDeviceProp deviceProps;
    TensorMetadataCache<TensorAccessor<void>> accessors;

    template <typename T>
    inline TensorAccessor<T>* accessorPtr(HfTensor* t) {
        if (t == nullptr) return nullptr;
        auto ptr = accessors.get(t, [](HfTensor* t) { return accessor<void>(t); });
        return reinterpret_cast<TensorAccessor<T>*>(ptr);
    }

    struct Compact {
        CudaTensorManager* self;

        Compact(CudaTensorManager* self) : self(self) {}
        template <typename Data>
        void operator ()(Data* dst, HfTensor* t) {
            constexpr int threads = 256;
            int blocks = (t->numel + threads - 1) / threads;
            compact<<<blocks, threads, 0>>>(dst, accessor<Data>(t));
        }
    } runCompact {this};

    struct Teop {
        CudaTensorManager* self;

        Teop(CudaTensorManager* self) : self(self) {}
        template <typename Data>
        void operator ()(HfTensor* target, const HfTensorElementOpsExpr& expr) {
            constexpr int threads = 256;
            int blocks = (target->numel + threads - 1) / threads;
            eval_teop<<<blocks, threads, 0>>>(accessor<Data>(target), mapExpr<Data>(expr));
        }
    } runTeop {this};

public:
    CudaTensorManager(int device) : TensorManager(HF_DEVICE_CUDA, (uint32_t)device) {
        cudaGetDeviceProperties(&deviceProps, device);
    }

    std::string name() const override {
        return std::string(deviceProps.name);
    }

    unsigned int computeScore() const override {
        constexpr double flopsPerCorePerCycle = 2.0;
        const int smCount   = deviceProps.multiProcessorCount;
        const int coresPer  = cudaCoresPerSM(deviceProps.major, deviceProps.minor);
        const int totalCores = smCount * coresPer;
        double clockGHz = double(deviceProps.clockRate) / 1e6;
        double gflops = clockGHz * totalCores * flopsPerCorePerCycle;
        double memGB = deviceProps.totalGlobalMem / (1024.0*1024.0*1024.0);
        double bwGBs = estimateCudaMemBandwidthGBs(deviceProps);
        double llus = 15.0;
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
        if (cudaMalloc(&t->storage.data, total) != cudaSuccess)
            return false;
        t->storage.deleter_ctx = nullptr;
        t->storage.deleter = [](void*, void* data) {
            cudaFree(data);
        };
        t->storage.byte_offset = 0;
        t->storage.byte_size = total;
        return true;
    }

    void release(HfTensor* t) override {
        accessors.clear(t);
    }

    void zero(HfTensor* t) override {
        cudaMemset(t->storage.data, 0, t->storage.byte_size);
    }

    void getData(HfTensor* t, void* data, uint32_t maxBytes) {
        if (t->descriptor.layout == HF_DENSE) {
            std::size_t copySize = std::min(maxBytes, t->storage.byte_size);
            cudaMemcpy(data, t->storage.data, copySize, cudaMemcpyDeviceToHost);
        } else if (t->descriptor.layout == HF_VIEW) {
            void* temp;
            std::size_t elsize = hf_dtype_byte_size(t->descriptor.dtype);
            if (cudaMalloc(&temp, t->numel * elsize) != cudaSuccess)
                throw std::runtime_error("cannot allocate temp buffer for tensor data copy");
            switch (elsize) {
                case 1: runCompact((char*)temp, t); break;
                case 2: runCompact((uint16_t*)temp, t); break;
                case 4: runCompact((uint32_t*)temp, t); break;
                case 8: runCompact((uint64_t*)temp, t); break;
            }
            std::size_t copySize = std::min(maxBytes, uint32_t(t->numel * elsize));
            cudaMemcpy(data, temp, copySize, cudaMemcpyDeviceToHost);
            cudaFree(temp);
        } else {
            throw std::logic_error("not implemented");
        }
    }

    void setData(HfTensor* t, const void* data) override {
        if (t->descriptor.layout != HF_DENSE)
            throw std::logic_error("not implemented");
        cudaMemcpy(t->storage.data, data, t->storage.byte_size, cudaMemcpyHostToDevice);
    }

    void teop(HfTensor* t, const HfTensorElementOpsExpr& expr) override {
        dispatch(t->descriptor.dtype, runTeop, t, expr);
    }
};

HOTFISH_LOCAL std::vector<TensorManagerPtr> createTensorCudaManagers() {
    std::vector<TensorManagerPtr> managers {};
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    for (int d = 0; d < deviceCount; ++ d)
        managers.emplace_back(std::make_unique<CudaTensorManager>(d));
    return managers;
}
