// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"

#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
#include <cuda_runtime_api.h>
#include <cstring>
#include <unistd.h>

namespace {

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
    LinuxCudaAllocation(IVulkanDevice& device, const VkBufferCreateInfo& info) : device(device) {
        getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device.vkDevice, "vkGetMemoryFdKHR"));
        getSemaphoreFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            vkGetDeviceProcAddr(device.vkDevice, "vkGetSemaphoreFdKHR"));
        if (!getMemoryFd || !getSemaphoreFd)
            throw std::runtime_error("the Vulkan device does not support CUDA sharing via external file descriptors");

        const auto physical = device.vkPhysicalDevice();
        VkPhysicalDeviceExternalBufferInfo externalInfo{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
            .usage = info.usage, .handleType = memoryHandle,
        };
        VkExternalBufferProperties capabilities{.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(physical, &externalInfo, &capabilities);
        VkPhysicalDeviceExternalSemaphoreInfo semaphoreInfo{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO, .handleType = semaphoreHandle,
        };
        VkExternalSemaphoreProperties semaphoreCapabilities{.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        vkGetPhysicalDeviceExternalSemaphoreProperties(physical, &semaphoreInfo, &semaphoreCapabilities);
        if (!(capabilities.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ||
            !(semaphoreCapabilities.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT))
            throw std::runtime_error("the Vulkan device cannot export the memory and semaphores required for CUDA sharing");

        index = cudaDeviceFor(physical);
        DeviceScope select(index);
        try {
            createBuffer(info);
            checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "creating the CUDA handoff stream");
            makeSemaphore(vulkanReady, cudaWait);
            makeSemaphore(cudaReady, cudaSignal);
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

    IBuffer::ExternalMemory acquire() override {
        DeviceScope select(index);
        _handoffBuffer(device, buffer, true, true, vulkanReady);
        cudaExternalSemaphoreWaitParams args{};
        checkCuda(cudaWaitExternalSemaphoresAsync(&cudaWait, &args, 1, stream), "waiting for Vulkan in CUDA");
        checkCuda(cudaStreamSynchronize(stream), "acquiring the CUDA tensor on the host");
        return {data, index};
    }

    void release() override {
        DeviceScope select(index);
        // Framework work can have used any CUDA stream while the lease was open.
        checkCuda(cudaDeviceSynchronize(), "completing framework work on the shared CUDA tensor");
        cudaExternalSemaphoreSignalParams args{};
        checkCuda(cudaSignalExternalSemaphoresAsync(&cudaSignal, &args, 1, stream), "signaling Vulkan from CUDA");
        _handoffBuffer(device, buffer, false, true, cudaReady);
    }

private:
    static constexpr auto memoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    static constexpr auto semaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    IVulkanDevice& device;
    int index;
    PFN_vkGetMemoryFdKHR getMemoryFd;
    PFN_vkGetSemaphoreFdKHR getSemaphoreFd;
    cudaExternalMemory_t imported = nullptr;
    void* data = nullptr;
    cudaStream_t stream = nullptr;
    VkSemaphore vulkanReady = VK_NULL_HANDLE, cudaReady = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cudaWait = nullptr, cudaSignal = nullptr;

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
        if (stream) cudaStreamSynchronize(stream);
        if (cudaWait) cudaDestroyExternalSemaphore(cudaWait);
        if (cudaSignal) cudaDestroyExternalSemaphore(cudaSignal);
        if (stream) cudaStreamDestroy(stream);
        if (data) cudaFree(data);
        if (imported) cudaDestroyExternalMemory(imported);
        if (vulkanReady) vkDestroySemaphore(device.vkDevice, vulkanReady, nullptr);
        if (cudaReady) vkDestroySemaphore(device.vkDevice, cudaReady, nullptr);
        if (buffer) vkDestroyBuffer(device.vkDevice, buffer, nullptr);
        if (memory) vkFreeMemory(device.vkDevice, memory, nullptr);
    }
};

} // namespace
#endif

std::unique_ptr<CudaSharedAllocation> _allocateCudaSharedBuffer(IVulkanDevice& device, const VkBufferCreateInfo& info) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    return std::make_unique<LinuxCudaAllocation>(device, info);
#else
    throw std::runtime_error("CUDA-shared buffers require a Linux build with HOTFISH_ENABLE_CUDA enabled");
#endif
}
