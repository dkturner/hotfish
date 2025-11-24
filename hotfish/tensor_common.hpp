#ifndef INC_HOTFISH_TENSOR_COMMON_HPP
#define INC_HOTFISH_TENSOR_COMMON_HPP

#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <hotfish/physics/tensor.hpp>

class TensorManager {
public:
    const HfDevice device;
    TensorManager(uint32_t deviceType, uint32_t deviceIndex) : device { deviceType, deviceIndex } {}
    virtual ~TensorManager() = default;
    virtual std::string name() const = 0;
    virtual bool allocStorage(HfTensor* t) = 0;
    virtual void zero(HfTensor* t) = 0;
};

using TensorManagerPtr = std::unique_ptr<TensorManager>;

struct AvailableDevices {
    std::vector<TensorManagerPtr> managers;
    std::vector<HfDevice> devices;
};

struct HfTensorStorage {
    void* data;
    uint32_t byte_offset;
    uint32_t byte_size;
    HfTensorDeleter deleter;
    void* deleter_ctx;
};

struct HfTensor {
    std::atomic<int32_t> refcount{1};
    TensorManager* manager;
    HfTensorDescriptor descriptor;
    HfTensorStorage storage;
};

HOTFISH_LOCAL const AvailableDevices& availableDevices();
HOTFISH_LOCAL TensorManagerPtr createTensorCpuManager();
HOTFISH_LOCAL std::vector<TensorManagerPtr> createTensorCudaManagers();

#endif // INC_HOTFISH_TENSOR_COMMON_HPP
