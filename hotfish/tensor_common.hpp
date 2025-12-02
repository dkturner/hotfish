#ifndef INC_HOTFISH_TENSOR_COMMON_HPP
#define INC_HOTFISH_TENSOR_COMMON_HPP

#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <hotfish/physics/tensor.hpp>

class TensorManager;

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
    std::size_t numel;
};

class TensorManager {
public:
    const HfDevice device;
    TensorManager(uint32_t deviceType, uint32_t deviceIndex) : device { deviceType, deviceIndex } {}
    virtual ~TensorManager() = default;
    virtual std::string name() const = 0;
    virtual unsigned int computeScore() const = 0;
    virtual bool allocStorage(HfTensor* t) = 0;
    virtual void release(HfTensor* t) = 0;
    virtual void zero(HfTensor* t) = 0;
    virtual void getData(HfTensor* t, void* data, uint32_t maxBytes) = 0;
    virtual void setData(HfTensor* t, const void* data) = 0;
    virtual void teop(HfTensor* t, const HfTensorElementOpsExpr& expr) = 0;
};

using TensorManagerPtr = std::unique_ptr<TensorManager>;

struct AvailableDevices {
    std::vector<TensorManagerPtr> managers;
    std::vector<HfDevice> devices;
};

HOTFISH_LOCAL const AvailableDevices& availableDevices();
HOTFISH_LOCAL TensorManagerPtr createTensorCpuManager();

#ifdef BUILDING_HOTFISH_CUDA_SUPPORT
HOTFISH_LOCAL std::vector<TensorManagerPtr> createTensorCudaManagers();
#endif

struct ComputeScore {
    static constexpr double wFlops = 1.0;
    static constexpr double wBW    = 0.6;
    static constexpr double wMem   = 0.3;
    static constexpr double wLat   = 0.4;

    static constexpr unsigned int estimate(double gflops, double memGB, double bwGBs, double llus) {
        double score =
            wFlops * std::log10(std::max(gflops, 1.0))
            +  wBW * std::log10(std::max(bwGBs, 1.0))
            + wMem * std::log10(std::max(memGB, 0.1))
            - wLat * std::log10(std::max(llus, 1.0));
        return (unsigned int)(1000.0 * score);
    }
};

#endif // INC_HOTFISH_TENSOR_COMMON_HPP
