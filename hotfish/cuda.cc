// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE

#include "common.hpp"

#ifdef BUILD_CUDA_SUPPORT
#include <cuda_runtime_api.h>
#include <cstring>
#ifdef _WIN64
#include <Windows.h>
#include <VersionHelpers.h>
#endif

class CudaDevice : public ICudaDevice {
  public:
    CudaDevice(IVulkanWindow* window) {
        this->window = window;
        this->_deviceIndex = -1;
        int deviceCount;
        uint8_t* deviceUUID = window->vkDeviceUUID();
        cudaGetDeviceCount(&deviceCount);
        for (int i = 0; i < deviceCount; ++ i) {
            cudaGetDeviceProperties(&props, i);
            if (props.computeMode == cudaComputeModeProhibited)
                continue;
            if (memcmp(&props.uuid, deviceUUID, VK_UUID_SIZE) != 0)
                continue;
            this->_deviceIndex = i;
            cudaSetDevice(i);
            setHandleTypes();
            break;
        }
    }

    virtual ~CudaDevice() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

    int deviceIndex() const override {
        return _deviceIndex;
    }

    std::pair<int, int> computeCapability() const override {
        return std::pair<int, int>(props.major, props.minor);
    }

    void deviceSynchronize() override {
        cudaDeviceSynchronize();
    }

    void* mapBuffer(hotfish::Buffer* buffer) override {
        auto it = memory.find(buffer);
        if (it != memory.end())
            return it->second.first;
        auto vkBuf = static_cast<IBuffer*>(buffer);
        if (_deviceIndex < 0)
            return nullptr;
        cudaExternalMemoryHandleDesc externalMemoryHandleDesc = {};

        if (memoryHandleType & VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
            externalMemoryHandleDesc.type =
                cudaExternalMemoryHandleTypeOpaqueWin32;
        } else if (memoryHandleType &
                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
            externalMemoryHandleDesc.type =
                cudaExternalMemoryHandleTypeOpaqueWin32Kmt;
        } else if (memoryHandleType &
                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
            externalMemoryHandleDesc.type =
                cudaExternalMemoryHandleTypeOpaqueFd;
        } else {
            throw std::runtime_error("Cannot match system handle type");
        }

        externalMemoryHandleDesc.size = buffer->size();

#ifdef _WIN64
        externalMemoryHandleDesc.handle.win32.handle =
            (HANDLE)getMemHandle(vkBuf->deviceMemory(), memoryHandleType);
#else
        externalMemoryHandleDesc.handle.fd =
            (int)(uintptr_t)getMemHandle(vkBuf->deviceMemory(), memoryHandleType);
#endif

        cudaExternalMemory_t cudaMem;
        if (cudaImportExternalMemory(&cudaMem, &externalMemoryHandleDesc) != cudaSuccess)
            return 0;

        cudaExternalMemoryBufferDesc externalMemBufferDesc = {};
        externalMemBufferDesc.offset = 0;
        externalMemBufferDesc.size = buffer->size();
        externalMemBufferDesc.flags = 0;

        void* cudaPtr = nullptr;
        if (cudaExternalMemoryGetMappedBuffer(
                &cudaPtr, cudaMem, &externalMemBufferDesc) != cudaSuccess)
            return 0;
        memory.emplace(buffer, std::pair<void*, cudaExternalMemory_t>(cudaPtr, cudaMem));
        return cudaPtr;
    }

    hotfish::cuda_mapped_semaphore_t mapSemaphore(hotfish::Semaphore* semaphore) override {
        auto it = semaphores.find(semaphore);
        if (it != semaphores.end())
            return it->second;
        cudaExternalSemaphore_t cudaSem = nullptr;
        cudaExternalSemaphoreHandleDesc desc {};
        VkSemaphore vkSem = static_cast<ISemaphore*>(semaphore)->vkSemaphore;
        VkDevice device = window->vkDevice;
#ifdef _WIN64
        VkExternalSemaphoreHandleTypeFlagBits handleType;

        if (IsWindows8OrGreater())
            handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        else
            handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
        desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
        VkSemaphoreGetWin32HandleInfoKHR semaphoreGetWin32HandleInfoKHR = {};
        semaphoreGetWin32HandleInfoKHR.sType =
            VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
        semaphoreGetWin32HandleInfoKHR.pNext = nullptr;
        semaphoreGetWin32HandleInfoKHR.semaphore = vkSem;
        semaphoreGetWin32HandleInfoKHR.handleType = handleType;
        PFN_vkGetSemaphoreWin32HandleKHR fpGetSemaphoreWin32HandleKHR =
            (PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(
                device, "vkGetSemaphoreWin32HandleKHR");
        if (fpGetSemaphoreWin32HandleKHR == nullptr)
            throw std::runtime_error("vkGetSemaphoreWin32HandleKHR not available");
        if (fpGetSemaphoreWin32HandleKHR(
                device, &semaphoreGetWin32HandleInfoKHR,
                &desc.handle.win32.handle) != VK_SUCCESS)
            throw std::runtime_error("Failed to retrieve handle for semaphore");
#else
        desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
        VkSemaphoreGetFdInfoKHR semaphoreGetFdInfoKHR = {};
        semaphoreGetFdInfoKHR.sType =
            VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        semaphoreGetFdInfoKHR.pNext = nullptr;
        semaphoreGetFdInfoKHR.semaphore = vkSem;
        semaphoreGetFdInfoKHR.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

        PFN_vkGetSemaphoreFdKHR fpGetSemaphoreFdKHR = {};
        fpGetSemaphoreFdKHR = (PFN_vkGetSemaphoreFdKHR)
            vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR");
        if (!fpGetSemaphoreFdKHR)
            throw std::runtime_error("vkGetSemaphoreFdKHR is not available");
        if (fpGetSemaphoreFdKHR(device, &semaphoreGetFdInfoKHR, &desc.handle.fd) != VK_SUCCESS)
            throw std::runtime_error("Failed to retrieve handle for semaphore");
#endif 
        desc.flags = 0;
        if (cudaImportExternalSemaphore(&cudaSem, &desc) != cudaSuccess)
            throw std::runtime_error("Failed to import external semaphore");
        semaphores.emplace(semaphore, cudaSem);
        semaphoresReverse.emplace(cudaSem, static_cast<ISemaphore*>(semaphore));
        return cudaSem;
    }

    void queueSignal(hotfish::cuda_stream_t stream, hotfish::cuda_mapped_semaphore_t* semaphores, uint64_t* values, size_t count) override {
        std::vector<cudaExternalSemaphoreSignalParams> params(count);
        for (int i = 0; i < count; ++ i) {
            params[i].flags = 0;
            auto isem = semaphoresReverse.find(semaphores[i]);
            if (isem == semaphoresReverse.end())
                throw std::runtime_error("Bad cuda_mapped_semaphore_t handle");
            params[i].params.fence.value = values[i];
        }
        if (cudaSignalExternalSemaphoresAsync((cudaExternalSemaphore_t*)semaphores, params.data(), count, (cudaStream_t)stream) != cudaSuccess)
            throw std::runtime_error("Invalid CUDA semaphore handle");
    }

    void queueWait(hotfish::cuda_stream_t stream, hotfish::cuda_mapped_semaphore_t* semaphores, uint64_t* values, size_t count) override {
        std::vector<cudaExternalSemaphoreWaitParams> params(count);
        for (int i = 0; i < count; ++i) {
            params[i].flags = 0;
            auto isem = semaphoresReverse.find(semaphores[i]);
            if (isem == semaphoresReverse.end())
                throw std::runtime_error("Bad cuda_mapped_semaphore_t handle");
            params[i].params.fence.value = values[i];
        }
        if (cudaWaitExternalSemaphoresAsync((cudaExternalSemaphore_t*)semaphores, params.data(), count, (cudaStream_t)stream) != cudaSuccess)
            throw std::runtime_error("Invalid CUDA semaphore handle");
    }

   protected:
    void dispose(bool disposing) override {
        for (auto it : memory)
            cudaDestroyExternalMemory(it.second.second);
        for (auto it : semaphores)
            cudaDestroyExternalSemaphore((cudaExternalSemaphore_t)it.second);
    }

   private:
    IVulkanWindow* window;
    cudaDeviceProp props;
    int _deviceIndex;
    VkExternalMemoryHandleTypeFlagBits memoryHandleType;
    VkExternalSemaphoreHandleTypeFlagBits semaphoreHandleType;
    std::map<hotfish::Buffer*, std::pair<void*, cudaExternalMemory_t>> memory;
    std::map<hotfish::Semaphore*, hotfish::cuda_mapped_semaphore_t> semaphores;
    std::map<hotfish::cuda_mapped_semaphore_t, ISemaphore*> semaphoresReverse;

    void setHandleTypes() {
#ifdef _WIN64
        if (IsWindows8Point1OrGreater())
            memoryHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        else
            memoryHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
        if (IsWindows8OrGreater())
            semaphoreHandleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        else
            semaphoreHandleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
#else
        memoryHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        semaphoreHandleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
    }

    void* getMemHandle(VkDeviceMemory memory, VkExternalMemoryHandleTypeFlagBits handleType) {
#ifdef _WIN64
        HANDLE handle = 0;

        VkMemoryGetWin32HandleInfoKHR vkMemoryGetWin32HandleInfoKHR = {};
        vkMemoryGetWin32HandleInfoKHR.sType =
            VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
        vkMemoryGetWin32HandleInfoKHR.pNext = NULL;
        vkMemoryGetWin32HandleInfoKHR.memory = memory;
        vkMemoryGetWin32HandleInfoKHR.handleType = handleType;

        PFN_vkGetMemoryWin32HandleKHR fpGetMemoryWin32HandleKHR;
        fpGetMemoryWin32HandleKHR =
            (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(
                window->vkDevice, "vkGetMemoryWin32HandleKHR");
        if (!fpGetMemoryWin32HandleKHR) {
            throw std::runtime_error(
                "Failed to retrieve vkGetMemoryWin32HandleKHR!");
        }
        if (fpGetMemoryWin32HandleKHR(window->vkDevice,
                                      &vkMemoryGetWin32HandleInfoKHR,
                                      &handle) != VK_SUCCESS) {
            throw std::runtime_error("Failed to retrieve handle for buffer!");
        }
        return (void*)handle;
#else
        int fd = -1;

        VkMemoryGetFdInfoKHR vkMemoryGetFdInfoKHR = {};
        vkMemoryGetFdInfoKHR.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
        vkMemoryGetFdInfoKHR.pNext = NULL;
        vkMemoryGetFdInfoKHR.memory = memory;
        vkMemoryGetFdInfoKHR.handleType = handleType;

        PFN_vkGetMemoryFdKHR fpGetMemoryFdKHR;
        fpGetMemoryFdKHR = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(
            window->vkDevice, "vkGetMemoryFdKHR");
        if (!fpGetMemoryFdKHR) {
            throw std::runtime_error(
                "Failed to retrieve vkGetMemoryFdKHR!");
        }
        if (fpGetMemoryFdKHR(window->vkDevice, &vkMemoryGetFdInfoKHR, &fd) !=
            VK_SUCCESS) {
            throw std::runtime_error("Failed to retrieve handle for buffer!");
        }
        return (void*)(uintptr_t)fd;
#endif /* _WIN64 */
    }
};

ICudaDevice* _findCudaDevice(IVulkanWindow* window) {
    return new CudaDevice(window);
}

#else

class NoCudaDevice : public ICudaDevice {
    std::pair<int, int> computeCapability() const override { return std::pair<int, int>(0, 0); }
    void* mapBuffer(hotfish::Buffer* buffer) override { return nullptr; }
    int deviceIndex() const override { return 0; }
    hotfish::cuda_mapped_semaphore_t mapSemaphore(hotfish::Semaphore* semaphore) override { return 0; }
    void dispose(bool disposing) override {}
    void queueSignal(hotfish::cuda_stream_t stream,
                     hotfish::cuda_mapped_semaphore_t* semaphores,
                     uint64_t* values, size_t count) override {}
    void queueWait(hotfish::cuda_stream_t stream,
                   hotfish::cuda_mapped_semaphore_t* semaphores,
                   uint64_t* values, size_t count) override {}
    void deviceSynchronize() override {}
};

ICudaDevice* _findCudaDevice(IVulkanWindow* window) {
    return new NoCudaDevice();
}

#endif