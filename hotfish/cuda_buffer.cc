// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/tensor.hpp>

#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstring>
#include <map>
#include <mutex>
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

// A Vulkan release and CUDA wait open the scope; a CUDA signal and Vulkan acquire close it.
class CudaBufferHandoff {
public:
    CudaBufferHandoff(IVulkanDevice& device, int index, VkBuffer buffer, size_t offset, VkDeviceSize size)
        : device(device), index(index) {
        getSemaphoreFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            vkGetDeviceProcAddr(device.vkDevice, "vkGetSemaphoreFdKHR"));
        if (!getSemaphoreFd)
            throw std::runtime_error("stream handoff requires Vulkan external semaphore file descriptors");
        DeviceScope select(index);
        try {
            makeSemaphore(vulkanReady, cudaWait);
            makeSemaphore(cudaReady, cudaSignal);
            const VkCommandBufferAllocateInfo allocation{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = device.vkCommandPool(),
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2,
            };
            guard_config("allocating CUDA handoff commands",
                         vkAllocateCommandBuffers(device.vkDevice, &allocation, handoffs.data()));
            constexpr auto flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
            _recordBufferHandoff(device, handoffs[0], buffer, true, true, flags, offset, size);
            _recordBufferHandoff(device, handoffs[1], buffer, false, true, flags, offset, size);
        } catch (...) {
            dispose();
            throw;
        }
    }

    ~CudaBufferHandoff() {
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(index);
        dispose();
        if (previous >= 0)
            cudaSetDevice(previous);
    }

    void acquire(std::optional<std::uintptr_t> cudaStream) {
        DeviceScope select(index);
        if (!cudaStream && !stream)
            checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "creating the CUDA handoff stream");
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
    }

    void release() {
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

    bool externallyOwned() const noexcept { return ownedByCuda; }

private:
    IVulkanDevice& device;
    int index;
    PFN_vkGetSemaphoreFdKHR getSemaphoreFd;
    cudaStream_t stream = nullptr;
    VkSemaphore vulkanReady = VK_NULL_HANDLE, cudaReady = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cudaWait = nullptr, cudaSignal = nullptr;
    std::array<VkCommandBuffer, 2> handoffs{};
    std::shared_ptr<hotfish::ComputeSubmission> lastHandoff;
    std::optional<std::uintptr_t> activeStream;
    bool ownedByCuda = false;
    bool cudaSignaled = false;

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
        if (vulkanReady) vkDestroySemaphore(device.vkDevice, vulkanReady, nullptr);
        if (cudaReady) vkDestroySemaphore(device.vkDevice, cudaReady, nullptr);
        if (handoffs[0])
            vkFreeCommandBuffers(device.vkDevice, device.vkCommandPool(), handoffs.size(), handoffs.data());
    }
};

class LinuxCudaAllocation final : public CudaSharedAllocation {
public:
    LinuxCudaAllocation(IVulkanDevice& device, const VkBufferCreateInfo& info)
        : device(device), index(_cudaSharingDevice(device, info.usage)) {
        getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device.vkDevice, "vkGetMemoryFdKHR"));
        DeviceScope select(index);
        try {
            createBuffer(info);
            handoff = std::make_unique<CudaBufferHandoff>(device, index, buffer, 0, VK_WHOLE_SIZE);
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

    IBuffer::ExternalMemory acquire(std::optional<std::uintptr_t> stream, size_t, size_t) override {
        handoff->acquire(stream);
        return {data, index};
    }

    void release() override { handoff->release(); }
    bool externallyOwned() const noexcept override { return handoff->externallyOwned(); }

private:
    IVulkanDevice& device;
    int index;
    PFN_vkGetMemoryFdKHR getMemoryFd;
    cudaExternalMemory_t imported = nullptr;
    void* data = nullptr;
    std::unique_ptr<CudaBufferHandoff> handoff;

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

    void dispose() noexcept {
        handoff.reset();
        if (data) cudaFree(data);
        if (imported) cudaDestroyExternalMemory(imported);
        if (buffer) vkDestroyBuffer(device.vkDevice, buffer, nullptr);
        if (memory) vkFreeMemory(device.vkDevice, memory, nullptr);
    }
};

// The CUDA virtual memory API makes allocations that Vulkan can import. The static runtime
// resolves the driver entry points, so Hotfish does not link libcuda directly.
struct DriverApi {
    decltype(&cuMemCreate) create;
    decltype(&cuMemRelease) release;
    decltype(&cuMemAddressReserve) reserve;
    decltype(&cuMemAddressFree) addressFree;
    decltype(&cuMemMap) map;
    decltype(&cuMemUnmap) unmap;
    decltype(&cuMemSetAccess) setAccess;
    decltype(&cuMemGetAllocationGranularity) granularity;
    decltype(&cuMemExportToShareableHandle) exportHandle;
};

const DriverApi& driver() {
    static const DriverApi api = [] {
        DriverApi api{};
        const auto load = [](const char* name, auto& target) {
            void* function = nullptr;
            cudaDriverEntryPointQueryResult status{};
            checkCuda(cudaGetDriverEntryPoint(name, &function, cudaEnableDefault, &status),
                      "resolving a CUDA driver function");
            if (!function || status != cudaDriverEntryPointSuccess)
                throw std::runtime_error(std::string("the CUDA driver lacks ") + name);
            target = reinterpret_cast<std::remove_reference_t<decltype(target)>>(function);
        };
        load("cuMemCreate", api.create);
        load("cuMemRelease", api.release);
        load("cuMemAddressReserve", api.reserve);
        load("cuMemAddressFree", api.addressFree);
        load("cuMemMap", api.map);
        load("cuMemUnmap", api.unmap);
        load("cuMemSetAccess", api.setAccess);
        load("cuMemGetAllocationGranularity", api.granularity);
        load("cuMemExportToShareableHandle", api.exportHandle);
        return api;
    }();
    return api;
}

void checkDriver(CUresult result, const char* action) {
    if (result != CUDA_SUCCESS)
        throw std::runtime_error(std::string(action) + ": CUDA driver error " + std::to_string(int(result)));
}

struct Importable {
    CUmemGenericAllocationHandle handle;
    size_t size;
    int device;
    uint64_t serial;
};

struct ImportableRegistry {
    std::mutex mutex;
    std::map<std::uintptr_t, Importable> allocations;
    uint64_t serial = 0;
};

ImportableRegistry& importables() {
    static ImportableRegistry registry;
    return registry;
}

// Find the allocation containing an address. The caller holds the registry lock.
auto locateImportable(ImportableRegistry& registry, const void* pointer) {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    auto found = registry.allocations.upper_bound(address);
    if (found == registry.allocations.begin())
        return registry.allocations.end();
    --found;
    return address - found->first < found->second.size ? found : registry.allocations.end();
}

std::optional<std::pair<std::uintptr_t, Importable>> findImportable(const void* pointer) {
    auto& registry = importables();
    std::lock_guard lock(registry.mutex);
    const auto found = locateImportable(registry, pointer);
    if (found == registry.allocations.end())
        return std::nullopt;
    return *found;
}

struct ExportedImportable {
    std::uintptr_t base;
    Importable entry;
    int fd;
};

// Export while holding the registry lock, so a concurrent free cannot release the handle first.
// The descriptor keeps the physical memory alive even if the allocation is freed afterwards.
std::optional<ExportedImportable> exportImportable(const void* pointer) {
    auto& registry = importables();
    std::lock_guard lock(registry.mutex);
    const auto found = locateImportable(registry, pointer);
    if (found == registry.allocations.end())
        return std::nullopt;
    int fd = -1;
    checkDriver(driver().exportHandle(&fd, found->second.handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                "exporting CUDA memory to Vulkan");
    return ExportedImportable{found->first, found->second, fd};
}

constexpr VkBufferUsageFlags importUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

// Check that the device enabled external memory and can import an opaque descriptor into a buffer
// without a dedicated allocation, which CUDA virtual memory cannot provide.
void requireCudaImport(const IVulkanDevice& device) {
    if (!device.features.externalMemory)
        throw std::runtime_error("the Vulkan device was created without VK_KHR_external_memory_fd, "
                                 "so it cannot import CUDA memory");
    const VkPhysicalDeviceExternalBufferInfo info{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO, .usage = importUsage, .handleType = memoryHandle,
    };
    VkExternalBufferProperties capabilities{.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(device.vkPhysicalDevice(), &info, &capabilities);
    const auto features = capabilities.externalMemoryProperties.externalMemoryFeatures;
    if (!(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) || (features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
        throw std::runtime_error("the Vulkan device cannot import CUDA memory into storage buffers");
}

// Vulkan memory imported from a CUDA virtual memory allocation. CUDA keeps the same address,
// so external access only orders the two APIs.
class ImportedCudaAllocation final : public CudaSharedAllocation {
public:
    // Takes ownership of fd, a descriptor exported from source, and closes it if the import fails.
    ImportedCudaAllocation(IVulkanDevice& device, const Importable& source, void* address, int fd)
        : device(device), index(source.device), data(address) {
        try {
            if (cudaDeviceFor(device.vkPhysicalDevice()) != source.device)
                throw std::invalid_argument("the CUDA allocation belongs to another device than Vulkan");
            VkExternalMemoryBufferCreateInfo external{
                .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = memoryHandle,
            };
            const VkBufferCreateInfo info{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external, .size = source.size,
                .usage = importUsage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            guard_config("creating a buffer for CUDA memory", vkCreateBuffer(device.vkDevice, &info, nullptr, &buffer));
            VkMemoryRequirements requirements;
            vkGetBufferMemoryRequirements(device.vkDevice, buffer, &requirements);
            if (requirements.size > source.size)
                throw std::runtime_error("the CUDA allocation is smaller than Vulkan requires");
            VkPhysicalDeviceMemoryProperties properties;
            vkGetPhysicalDeviceMemoryProperties(device.vkPhysicalDevice(), &properties);
            uint32_t type = 0;
            while (type < properties.memoryTypeCount &&
                   (!(requirements.memoryTypeBits & (1u << type)) ||
                    !(properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
                ++type;
            if (type == properties.memoryTypeCount)
                throw std::runtime_error("no device-local Vulkan memory type can import CUDA memory");
            VkImportMemoryFdInfoKHR import{
                .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .handleType = memoryHandle, .fd = fd,
            };
            const VkMemoryAllocateInfo allocation{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &import,
                .allocationSize = source.size, .memoryTypeIndex = type,
            };
            guard_config("importing CUDA memory into Vulkan", vkAllocateMemory(device.vkDevice, &allocation, nullptr, &memory));
            fd = -1; // Vulkan owns the descriptor after a successful import.
            guard_config("binding imported CUDA memory", vkBindBufferMemory(device.vkDevice, buffer, memory, 0));
        } catch (...) {
            if (fd >= 0)
                close(fd);
            dispose();
            throw;
        }
    }

    ~ImportedCudaAllocation() override { dispose(); }

    IBuffer::ExternalMemory acquire(std::optional<std::uintptr_t> stream, size_t offset, size_t bytes) override {
        // PyTorch can suballocate unrelated tensors from the same CUDA allocation.
        if (!handoff || offset != handoffOffset || bytes != handoffBytes) {
            handoff = std::make_unique<CudaBufferHandoff>(device, index, buffer, offset, bytes);
            handoffOffset = offset;
            handoffBytes = bytes;
        }
        handoff->acquire(stream);
        return {data, index};
    }

    void release() override { handoff->release(); }
    bool externallyOwned() const noexcept override { return handoff && handoff->externallyOwned(); }

private:
    IVulkanDevice& device;
    int index;
    void* data;
    std::unique_ptr<CudaBufferHandoff> handoff;
    size_t handoffOffset = 0, handoffBytes = 0;

    void dispose() noexcept {
        handoff.reset();
        if (buffer) vkDestroyBuffer(device.vkDevice, buffer, nullptr);
        if (memory) vkFreeMemory(device.vkDevice, memory, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
    }
};

} // namespace
#endif

namespace hotfish::tensor {

void* allocateCudaMemory(size_t size, int cudaDevice) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    try {
        const auto& api = driver();
        DeviceScope select(cudaDevice);
        CUmemAllocationProp properties{};
        properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location = {CU_MEM_LOCATION_TYPE_DEVICE, cudaDevice};
        properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        size_t granularity = 0;
        checkDriver(api.granularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
                    "querying CUDA allocation granularity");
        const auto padded = (std::max<size_t>(size, 1) + granularity - 1) / granularity * granularity;
        CUmemGenericAllocationHandle handle;
        checkDriver(api.create(&handle, padded, &properties, 0), "allocating importable CUDA memory");
        CUdeviceptr address = 0;
        if (api.reserve(&address, padded, granularity, 0, 0) != CUDA_SUCCESS) {
            api.release(handle);
            return nullptr;
        }
        const CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, cudaDevice}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (api.map(address, padded, 0, handle, 0) != CUDA_SUCCESS) {
            api.addressFree(address, padded);
            api.release(handle);
            return nullptr;
        }
        if (api.setAccess(address, padded, &access, 1) != CUDA_SUCCESS) {
            api.unmap(address, padded);
            api.addressFree(address, padded);
            api.release(handle);
            return nullptr;
        }
        auto& registry = importables();
        std::lock_guard lock(registry.mutex);
        registry.allocations[address] = {handle, padded, cudaDevice, ++registry.serial};
        return reinterpret_cast<void*>(address);
    } catch (const std::exception&) {
        return nullptr;
    }
#else
    (void)size;
    (void)cudaDevice;
    return nullptr;
#endif
}

void freeCudaMemory(void* pointer) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    if (!pointer)
        return;
    Importable entry;
    {
        auto& registry = importables();
        std::lock_guard lock(registry.mutex);
        auto found = registry.allocations.find(reinterpret_cast<std::uintptr_t>(pointer));
        if (found == registry.allocations.end())
            return;
        entry = found->second;
        registry.allocations.erase(found);
    }
    const auto& api = driver();
    const auto address = reinterpret_cast<CUdeviceptr>(pointer);
    api.unmap(address, entry.size);
    api.addressFree(address, entry.size);
    api.release(entry.handle);
#else
    (void)pointer;
#endif
}

std::optional<CudaAllocation> findCudaAllocation(const void* pointer) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    if (auto found = findImportable(pointer))
        return CudaAllocation{reinterpret_cast<void*>(found->first), found->second.size, found->second.device,
                              found->second.serial};
#else
    (void)pointer;
#endif
    return std::nullopt;
}

BufferRegion importCudaBuffer(ResourceGroup& resources, const void* pointer) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    auto* group = dynamic_cast<IResourceGroup*>(&resources);
    if (!group)
        throw std::invalid_argument("CUDA memory import requires a Vulkan resource group");
    requireCudaImport(*group->device);
    const auto exported = exportImportable(pointer);
    if (!exported)
        throw std::invalid_argument("the pointer is not in memory from allocateCudaMemory");
    const auto& [base, entry, fd] = *exported;
    auto allocation = std::make_unique<ImportedCudaAllocation>(*group->device, entry, reinterpret_cast<void*>(base), fd);
    const BufferUsage usage = BufferUsageFlag::Storage | BufferUsageFlag::Writable | BufferUsageFlag::CudaShared;
    auto* buffer = group->own(_newImportedBuffer(*group->device, entry.size, usage, std::move(allocation)));
    const auto offset = reinterpret_cast<std::uintptr_t>(pointer) - base;
    return {buffer, offset, entry.size - offset};
#else
    (void)resources;
    (void)pointer;
    throw std::runtime_error("CUDA memory import requires a Linux build with HOTFISH_ENABLE_CUDA enabled");
#endif
}

} // namespace hotfish::tensor

extern "C" void* hotfish_cuda_malloc(size_t size, int device, void*) {
    return hotfish::tensor::allocateCudaMemory(size, device);
}

extern "C" void hotfish_cuda_free(void* pointer, size_t, int device, void* stream) {
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
    // PyTorch may return memory before work queued on its stream has finished.
    try {
        DeviceScope select(device);
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    } catch (const std::exception&) {
    }
#else
    (void)device;
    (void)stream;
#endif
    hotfish::tensor::freeCudaMemory(pointer);
}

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
