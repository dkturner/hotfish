#define HOTFISH_SAUCE

#include "tensor_common.hpp"
#include <cstring>

#include <iostream>

class CpuTensorManager : public TensorManager {
public:
    CpuTensorManager() : TensorManager(HF_DEVICE_CPU, 0) {}

    std::string name() const override { return "CPU"; }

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
        t->storage.deleter_ctx = nullptr;
        t->storage.deleter = [](void*, void* data) { 
            std::free(data); 
        };
        t->storage.byte_offset = 0;
        t->storage.byte_size = total;
        return true;
    }

    void zero(HfTensor* t) override {
        std:memset(t->storage.data, 0, t->storage.byte_size);
        float* x = (float*)t->storage.data;
        for (int i = 0; i < 3*6; ++ i)
            x[i] = i + 1;
    }
};

HOTFISH_LOCAL TensorManagerPtr createTensorCpuManager() {
    return std::make_unique<CpuTensorManager>();
}