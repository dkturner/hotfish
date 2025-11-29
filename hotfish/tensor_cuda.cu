#define HOTFISH_SAUCE

#include <cuda_runtime.h>
#include <stdexcept>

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

class CudaTensorManager : public TensorManager {
    cudaDeviceProp deviceProps;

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

    void zero(HfTensor* t) override {
        cudaMemset(t->storage.data, 0, t->storage.byte_size);
    }

    void getData(HfTensor* t, void* data, uint32_t maxBytes) {
        if (t->descriptor.layout != HF_DENSE)
            throw std::logic_error("not implemented");
        std::size_t copySize = std::min(maxBytes, t->storage.byte_size);
        cudaMemcpy(data, t->storage.data, copySize, cudaMemcpyDeviceToHost);
    }

    void setData(HfTensor* t, const void* data) override {
        if (t->descriptor.layout != HF_DENSE)
            throw std::logic_error("not implemented");
        cudaMemcpy(t->storage.data, data, t->storage.byte_size, cudaMemcpyHostToDevice);
    }

    void teop(HfTensor* t, const HfTensorElementOpsExpr& expr) override {
        throw std::logic_error("not implemented");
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