#define HOTFISH_SAUCE

#include "tensor_common.hpp"

class CudaTensorManager : public TensorManager {
    cudaDeviceProp deviceProps;

public:
    CudaTensorManager(int device) : TensorManager(HF_DEVICE_CUDA, (uint32_t)device) {
        cudaGetDeviceProperties(&deviceProps, device);
    }

    std::string name() const override {
        return std::string(deviceProps.name);
    }

    bool allocStorage(HfTensor* t) override {
        return false;
    }

    void zero(HfTensor* t) override {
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