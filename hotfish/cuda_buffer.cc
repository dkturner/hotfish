// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/tensor.hpp>

#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
#include <cuda_runtime_api.h>
#include <cstring>
#include <unistd.h>

namespace {

constexpr auto memoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr auto semaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

void checkCuda(cudaError_t result, const char* action) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
}

class DeviceScope {
public:
    explicit DeviceScope(int index) {
        checkCuda(cudaGetDevice(&previous), "getting the current CUDA device");
        checkCuda(cudaSetDevice(index), "selecting the CUDA device that matches Vulkan");
    }
    ~DeviceScope() { cudaSetDevice(previous); }
private:
    int previous;
};

int cudaDeviceFor(VkPhysicalDevice physical) {
    VkPhysicalDeviceIDProperties id{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
    vkGetPhysicalDeviceProperties2(physical, &properties);
    int count = 0;
    checkCuda(cudaGetDeviceCount(&count), "enumerating CUDA devices for Vulkan tensor sharing");
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp candidate{};
        checkCuda(cudaGetDeviceProperties(&candidate, i), "querying CUDA device properties");
        if (candidate.computeMode != cudaComputeModeProhibited &&
            std::memcmp(id.deviceUUID, candidate.uuid.bytes, VK_UUID_SIZE) == 0)
            return i;
    }
    throw std::runtime_error("no CUDA device matches the selected Vulkan device");
}

class LinuxCudaAllocation final : public CudaSharedAllocation {
public:
    LinuxCudaAllocation(IVulkanDevice& device, const VkBufferCreateInfo& info)
        : device(device), index(_cudaSharingDevice(device, info.usage)) {
        getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device.vkDevice, "vkGetMemoryFdKHR"));
        getSemaphoreFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            vkGetDeviceProcAddr(device.vkDevice, "vkGetSemaphoreFdKHR"));
        DeviceScope select(index);
        try {
            createBuffer(info);
            checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "creating the CUDA handoff stream");
            makeSemaphore(vulkanReady, cudaWait);
            makeSemaphore(cudaReady, cudaSignal);
            const VkCommandBufferAllocateInfo allocation{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = device.vkCommandPool(),
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2,
            };
            guard_config("allocating CUDA handoff commands",
                         vkAllocateCommandBuffers(device.vkDevice, &allocation, handoffs.data()));
            _recordBufferHandoff(device, handoffs[0], buffer, true, true, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
            _recordBufferHandoff(device, handoffs[1], buffer, false, true, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
        } catch (...) {
            dispose();
            throw;
        }
    }

    ~LinuxCudaAllocation() override {
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(index);
        dispose();
        if (previous >= 0)
            cudaSetDevice(previous);
    }

    IBuffer::ExternalMemory acquire(std::optional<std::uintptr_t> cudaStream) override {
        DeviceScope select(index);
        const auto target = cudaStream ? reinterpret_cast<cudaStream_t>(*cudaStream) : stream;
        if (cudaStream) {
            unsigned flags;
            checkCuda(cudaStreamGetFlags(target, &flags), "checking the external CUDA stream");
        }
        lastHandoff = _submitBufferHandoff(device, handoffs[0], true, vulkanReady);
        ownedByCuda = true;
        activeStream = cudaStream;
        cudaExternalSemaphoreWaitParams args{};
        checkCuda(cudaWaitExternalSemaphoresAsync(&cudaWait, &args, 1, target), "waiting for Vulkan in CUDA");
        if (!cudaStream) {
            lastHandoff->wait();
            checkCuda(cudaStreamSynchronize(stream), "acquiring the CUDA tensor on the host");
        }
        return {data, index};
    }

    void release() override {
        DeviceScope select(index);
        if (!cudaSignaled) {
            // A blocking scope allows the consumer to use any CUDA stream.
            if (!activeStream)
                checkCuda(cudaDeviceSynchronize(), "completing framework work on the shared CUDA tensor");
            const auto target = activeStream ? reinterpret_cast<cudaStream_t>(*activeStream) : stream;
            cudaExternalSemaphoreSignalParams args{};
            checkCuda(cudaSignalExternalSemaphoresAsync(&cudaSignal, &args, 1, target), "signaling Vulkan from CUDA");
            cudaSignaled = true;
        }
        lastHandoff = _submitBufferHandoff(device, handoffs[1], false, cudaReady);
        ownedByCuda = false;
        cudaSignaled = false;
        if (!activeStream)
            lastHandoff->wait();
        activeStream.reset();
    }

    bool externallyOwned() const noexcept override { return ownedByCuda; }

private:
    IVulkanDevice& device;
    int index;
    PFN_vkGetMemoryFdKHR getMemoryFd;
    PFN_vkGetSemaphoreFdKHR getSemaphoreFd;
    cudaExternalMemory_t imported = nullptr;
    void* data = nullptr;
    cudaStream_t stream = nullptr;
    VkSemaphore vulkanReady = VK_NULL_HANDLE, cudaReady = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cudaWait = nullptr, cudaSignal = nullptr;
    std::array<VkCommandBuffer, 2> handoffs{};
    std::shared_ptr<hotfish::ComputeSubmission> lastHandoff;
    std::optional<std::uintptr_t> activeStream;
    bool ownedByCuda = false;
    bool cudaSignaled = false;

    void createBuffer(VkBufferCreateInfo info) {
        VkExternalMemoryBufferCreateInfo external{
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .pNext = info.pNext, .handleTypes = memoryHandle,
        };
        info.pNext = &external;
        guard_config("creating an exportable CUDA buffer", vkCreateBuffer(device.vkDevice, &info, nullptr, &buffer));
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device.vkDevice, buffer, &requirements);
        VkPhysicalDeviceMemoryProperties properties;
        vkGetPhysicalDeviceMemoryProperties(device.vkPhysicalDevice(), &properties);
        uint32_t type = 0;
        while (type < properties.memoryTypeCount &&
               (!(requirements.memoryTypeBits & (1u << type)) ||
                !(properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++type;
        if (type == properties.memoryTypeCount)
            throw std::runtime_error("no compatible device-local memory for CUDA tensor sharing");
        VkMemoryDedicatedAllocateInfo dedicated{
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .buffer = buffer,
        };
        VkExportMemoryAllocateInfo exportInfo{
            .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .pNext = &dedicated, .handleTypes = memoryHandle,
        };
        VkMemoryAllocateInfo allocation{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &exportInfo,
            .allocationSize = requirements.size, .memoryTypeIndex = type,
        };
        guard_config("allocating exportable CUDA memory", vkAllocateMemory(device.vkDevice, &allocation, nullptr, &memory));
        guard_config("binding exportable CUDA memory", vkBindBufferMemory(device.vkDevice, buffer, memory, 0));

        VkMemoryGetFdInfoKHR request{
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = memory, .handleType = memoryHandle,
        };
        cudaExternalMemoryHandleDesc handle{};
        handle.type = cudaExternalMemoryHandleTypeOpaqueFd;
        handle.size = requirements.size;
        handle.flags = cudaExternalMemoryDedicated;
        guard_config("exporting Vulkan memory to CUDA", getMemoryFd(device.vkDevice, &request, &handle.handle.fd));
        const auto result = cudaImportExternalMemory(&imported, &handle);
        if (result != cudaSuccess)
            close(handle.handle.fd);
        checkCuda(result, "importing Vulkan memory into CUDA");
        cudaExternalMemoryBufferDesc mapping{};
        mapping.size = info.size;
        checkCuda(cudaExternalMemoryGetMappedBuffer(&data, imported, &mapping), "mapping the shared CUDA buffer");
    }

    void makeSemaphore(VkSemaphore& semaphore, cudaExternalSemaphore_t& target) {
        VkExportSemaphoreCreateInfo external{
            .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, .handleTypes = semaphoreHandle,
        };
        VkSemaphoreCreateInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &external};
        guard_config("creating an exportable Vulkan semaphore", vkCreateSemaphore(device.vkDevice, &info, nullptr, &semaphore));
        VkSemaphoreGetFdInfoKHR request{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, .semaphore = semaphore, .handleType = semaphoreHandle,
        };
        cudaExternalSemaphoreHandleDesc handle{};
        handle.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
        guard_config("exporting a Vulkan semaphore to CUDA", getSemaphoreFd(device.vkDevice, &request, &handle.handle.fd));
        const auto result = cudaImportExternalSemaphore(&target, &handle);
        if (result != cudaSuccess)
            close(handle.handle.fd);
        checkCuda(result, "importing a Vulkan semaphore into CUDA");
    }

    void dispose() noexcept {
        if (lastHandoff) {
            try { lastHandoff->wait(); } catch (...) {}
        }
        if (ownedByCuda) cudaDeviceSynchronize();
        if (stream) cudaStreamSynchronize(stream);
        if (cudaWait) cudaDestroyExternalSemaphore(cudaWait);
        if (cudaSignal) cudaDestroyExternalSemaphore(cudaSignal);
        if (stream) cudaStreamDestroy(stream);
        if (data) cudaFree(data);
        if (imported) cudaDestroyExternalMemory(imported);
        if (vulkanReady) vkDestroySemaphore(device.vkDevice, vulkanReady, nullptr);
        if (cudaReady) vkDestroySemaphore(device.vkDevice, cudaReady, nullptr);
        if (handoffs[0])
            vkFreeCommandBuffers(device.vkDevice, device.vkCommandPool(), handoffs.size(), handoffs.data());
        if (buffer) vkDestroyBuffer(device.vkDevice, buffer, nullptr);
        if (memory) vkFreeMemory(device.vkDevice, memory, nullptr);
    }
};

} // namespace
#endif

int _cudaSharingDevice(const IVulkanDevice& device, VkBufferUsageFlags usage) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    if (!vkGetDeviceProcAddr(device.vkDevice, "vkGetMemoryFdKHR") ||
        !vkGetDeviceProcAddr(device.vkDevice, "vkGetSemaphoreFdKHR"))
        throw std::runtime_error("the Vulkan device does not support CUDA sharing via external file descriptors");

    const auto physical = device.vkPhysicalDevice();
    const VkPhysicalDeviceExternalBufferInfo externalInfo{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .usage = usage, .handleType = memoryHandle,
    };
    VkExternalBufferProperties capabilities{.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(physical, &externalInfo, &capabilities);
    const VkPhysicalDeviceExternalSemaphoreInfo semaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO, .handleType = semaphoreHandle,
    };
    VkExternalSemaphoreProperties semaphoreCapabilities{.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    vkGetPhysicalDeviceExternalSemaphoreProperties(physical, &semaphoreInfo, &semaphoreCapabilities);
    if (!(capabilities.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ||
        !(semaphoreCapabilities.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT))
        throw std::runtime_error("the Vulkan device cannot export the memory and semaphores required for CUDA sharing");
    return cudaDeviceFor(physical);
#else
    throw std::runtime_error("CUDA-shared buffers require a Linux build with HOTFISH_ENABLE_CUDA enabled");
#endif
}

std::unique_ptr<CudaSharedAllocation> _allocateCudaSharedBuffer(IVulkanDevice& device, const VkBufferCreateInfo& info) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    return std::make_unique<LinuxCudaAllocation>(device, info);
#else
    throw std::runtime_error("CUDA-shared buffers require a Linux build with HOTFISH_ENABLE_CUDA enabled");
#endif
}

void hotfish::tensor::copyCudaRows(int cudaDevice, void* destination, size_t destinationPitch,
                                  const void* source, size_t sourcePitch, size_t width, size_t rows) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    DeviceScope select(cudaDevice);
    checkCuda(cudaMemcpy2D(destination, destinationPitch, source, sourcePitch, width, rows, cudaMemcpyDeviceToDevice),
              "copying tensor rows on CUDA");
#else
    throw std::runtime_error("CUDA tensor copies require a Linux build with HOTFISH_ENABLE_CUDA enabled");
#endif
}
