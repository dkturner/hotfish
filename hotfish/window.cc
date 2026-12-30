// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <hotfish/displays.hpp>
#include "debug.hpp"
#include "platform_file_drag.hpp"
#include <cstring>
#include <fstream>


template<typename Base>
class BaseResourceGroup : public Base, public IResourceOwner, public IResourceGroup {
public:
    BaseResourceGroup(IVulkanDevice* device) : IResourceGroup(device) {}

    void ensureValidState() {
        if (disposed())
            throw std::runtime_error("resource group has been disposed");
    }

    std::unique_ptr<hotfish::ResourceGroup> addResourceGroup() override;

    std::unique_ptr<hotfish::PipelineBuilder> addPipeline() override {
        ensureValidState();
        auto pb = _newPipelineBuilder(requireGraphics(), this);
        attach(pb);
        return std::unique_ptr<hotfish::PipelineBuilder>(pb);
    }

    hotfish::ComputePipeline* addComputePipeline(const hotfish::Shader& shader,
            uint32_t bindingCount, uint32_t pushConstantBytes, uint32_t storageImageCount) override {
        ensureValidState();
        return own(_newComputePipeline(*device, shader, bindingCount, pushConstantBytes, storageImageCount));
    }

    std::unique_ptr<hotfish::DescriptorSetBuilder> addDescriptorSet() override {
        ensureValidState();
        auto db = _newDescriptorSetBuilder(requireGraphics(), this, this);
        attach(db);
        return std::unique_ptr<hotfish::DescriptorSetBuilder>(db);
    }

    hotfish::RenderPass* addRenderPass(int multisampleLevel) override {
        ensureValidState();
        if (!window())
            throw std::logic_error("a presentation pass requires a window; specify an image target");
        return own(std::unique_ptr<IRenderPass>(_newRenderPass(device, multisampleLevel)));
    }

    hotfish::RenderPass* addRenderPass(hotfish::Image* target) override {
        return addRenderPass(target, hotfish::MSAA_NONE);
    }

    hotfish::RenderPass* addRenderPass(hotfish::Image* target, hotfish::MultisampleLevel level) override {
        ensureValidState();
        auto* image = dynamic_cast<IVulkanImage*>(target);
        if (!image || !image->renderTarget || image->activeGroup()->device != device)
            throw std::invalid_argument("render pass requires an allocated target image from this device");
        return own(std::unique_ptr<IRenderPass>(_newRenderPass(requireGraphics(), level, image)));
    }

    hotfish::Buffer* allocateBuffer(size_t size, hotfish::BufferUsage usage) override {
        ensureValidState();
        return own(std::unique_ptr<IBuffer>(_newBuffer(device, this, size, usage)));
    }

    hotfish::Image* allocateImage(uint32_t width, uint32_t height, hotfish::ImageFormat format,
                                 bool cubemap, bool storage) override {
        ensureValidState();
        return own(std::unique_ptr<IVulkanImage>(_allocateImage(requireGraphics(), width, height, format, cubemap, storage)));
    }

    hotfish::Image* loadImage(std::istream& stream) override {
        ensureValidState();
        ImageReader image(stream);
        return _newImage(device, this, &image);
    }

    hotfish::Image* loadImage(const char* data, size_t size) override {
        ensureValidState();
        ImageReader image(data, size);
        return _newImage(device, this, &image);
    }

    hotfish::Image* loadImage(const hotfish::ImageDescriptor& descriptor, const char* data) override {
        ensureValidState();
        return _newImage(device, this, &descriptor, data);
    }

    hotfish::Semaphore* createSemaphore(uint64_t initialValue) override {
        ensureValidState();
        return own(std::unique_ptr<ISemaphore>(_newSemaphore(device, this, initialValue)));
    }

    hotfish::Device* ownerDevice() const override { return device->publicDevice(); }

   private:
    IVulkanWindow* window() override { return dynamic_cast<IVulkanWindow*>(device); }

    IVulkanDevice* requireGraphics() {
        if (!device->supportsGraphics())
            throw std::logic_error("graphics resources require a graphics-capable device");
        return device;
    }
};


class SubResourceGroup : public BaseResourceGroup<hotfish::ResourceGroup>
{
public:
    SubResourceGroup(hotfish::ResourceGroup *parent, IVulkanDevice *device) :
        BaseResourceGroup(device)
    {
        this->parentGroup = parent;
    }

    virtual ~SubResourceGroup() {
        static_cast<IResourceOwner*>(this)->dispose();
    }

    const hotfish::ResourceGroup *parent() const override
    {
        return this->parentGroup;
    }

protected:
    void dispose(bool disposing) override {
        closeResources();
        parentGroup = nullptr;
    }

private:
    hotfish::ResourceGroup *parentGroup;
};


template <typename Base>
std::unique_ptr<hotfish::ResourceGroup> BaseResourceGroup<Base>::addResourceGroup()
{
    ensureValidState();
    auto rg = new SubResourceGroup(this, device);
    attach(rg);
    return std::unique_ptr<hotfish::ResourceGroup>(rg);
}

static bool hasExtension(std::span<const VkExtensionProperties> extensions, std::string_view name) {
    return std::ranges::any_of(extensions, [name](const auto& extension) {
        return extension.extensionName == name;
    });
}

// The Vulkan headers expose this name only when beta extensions are enabled.
static constexpr const char* portabilitySubset = "VK_KHR_portability_subset";

static std::vector<VkExtensionProperties> deviceExtensions(VkPhysicalDevice device) {
    uint32_t count = 0;
    guard_config("counting Vulkan device extensions",
                 vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr));
    std::vector<VkExtensionProperties> extensions(count);
    guard_config("enumerating Vulkan device extensions",
                 vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data()));
    extensions.resize(count);
    return extensions;
}

// Enable only the storage-buffer operation used by floating-point scatter.
static VkPhysicalDeviceShaderAtomicFloatFeaturesEXT enableFloatAtomicAdd(
        VkPhysicalDevice device, std::span<const VkExtensionProperties> available, std::vector<const char*>& extensions) {
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT enabled{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    if (hasExtension(available, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
        auto supported = enabled;
        VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &supported};
        vkGetPhysicalDeviceFeatures2(device, &features);
        if (supported.shaderBufferFloat32AtomicAdd) {
            enabled.shaderBufferFloat32AtomicAdd = VK_TRUE;
            extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        }
    }
    return enabled;
}

static VkInstance createInstance(const char* title, bool validation,
                                 std::span<const char* const> extensions = {}) {
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = title;
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "hotfish";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    uint32_t extensionCount = 0;
    guard_config("counting Vulkan instance extensions",
                 vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr));
    std::vector<VkExtensionProperties> availableExtensions(extensionCount);
    guard_config("enumerating Vulkan instance extensions",
                 vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, availableExtensions.data()));
    availableExtensions.resize(extensionCount);

    std::vector<const char*> enabledExtensions(extensions.begin(), extensions.end());
    if (hasExtension(availableExtensions, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        enabledExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    createInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size());
    createInfo.ppEnabledExtensionNames = enabledExtensions.data();

    createInfo.enabledLayerCount = 0;
    const char* validationLayer = "VK_LAYER_KHRONOS_validation";
    if (validation) {
        uint32_t layerCount;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> availableLayers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
        bool validationSupported = false;
        for (const auto& layerProperties : availableLayers) {
            if (strncmp(layerProperties.layerName,
                        validationLayer, 27) == 0)
                validationSupported = true;
        }
        if (validationSupported) {
            createInfo.enabledLayerCount = 1;
            createInfo.ppEnabledLayerNames = &validationLayer;
        }
    }

    VkInstance instance = VK_NULL_HANDLE;
    auto result = vkCreateInstance(&createInfo, nullptr, &instance);
    if (result != VK_SUCCESS) {
        // Try without validation - pybind11 seems to break this?
        createInfo.enabledLayerCount = 0;
        result = vkCreateInstance(&createInfo, nullptr, &instance);
        if (result != VK_SUCCESS)
            throw std::runtime_error("failed to create instance!");
    }
    return instance;
}

// Ray queries are independent of the dedicated ray tracing pipeline.
// This object owns the feature chain through vkCreateDevice.
struct RayFeatures {
    VkPhysicalDeviceRayQueryFeaturesKHR query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceBufferDeviceAddressFeatures address{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    static constexpr const char* required[] = {VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};

    bool supported(VkPhysicalDevice device, std::span<const VkExtensionProperties> extensions) {
        for (auto name : required)
            if (!hasExtension(extensions, name)) return false;
        VkFormatProperties format;
        vkGetPhysicalDeviceFormatProperties(device, VK_FORMAT_R32G32B32_SFLOAT, &format);
        if (!(format.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR))
            return false;
        address.pNext = &acceleration;
        acceleration.pNext = &query;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &address};
        vkGetPhysicalDeviceFeatures2(device, &features);
        return address.bufferDeviceAddress && acceleration.accelerationStructure && query.rayQuery;
    }

    bool enable(VkPhysicalDevice device, std::span<const VkExtensionProperties> available,
                std::vector<const char*>& extensions, void*& next, VkBool32* coreAddress = nullptr) {
        if (!supported(device, available)) return false;
        for (auto name : required) extensions.push_back(name);
        query.pNext = next;
        acceleration = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &query, VK_TRUE};
        if (coreAddress) {
            *coreAddress = VK_TRUE;
            next = &acceleration;
        } else {
            address = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &acceleration, VK_TRUE};
            next = &address;
        }
        return true;
    }
};

static uint32_t videoFamilyFor(VkPhysicalDevice device, std::span<const VkExtensionProperties> extensions) {
#if defined(VK_KHR_video_encode_h264)
    if (hasExtension(extensions, VK_KHR_VIDEO_QUEUE_EXTENSION_NAME) &&
        hasExtension(extensions, VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME) &&
        hasExtension(extensions, VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME)) {
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties2(device, &count, nullptr);
        std::vector<VkQueueFamilyVideoPropertiesKHR> video(count, {VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR});
        std::vector<VkQueueFamilyQueryResultStatusPropertiesKHR> status(count,
            {VK_STRUCTURE_TYPE_QUEUE_FAMILY_QUERY_RESULT_STATUS_PROPERTIES_KHR});
        for (uint32_t i = 0; i < count; ++i) video[i].pNext = &status[i];
        std::vector<VkQueueFamilyProperties2> families(count);
        for (uint32_t i = 0; i < count; ++i)
            families[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, &video[i]};
        vkGetPhysicalDeviceQueueFamilyProperties2(device, &count, families.data());
        for (uint32_t i = 0; i < count; ++i) {
            auto flags = families[i].queueFamilyProperties.queueFlags;
            if (status[i].queryResultStatusSupport && (flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) &&
                (flags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) &&
                (video[i].videoCodecOperations & VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR))
                return i;
        }
    }
#endif
    return VK_QUEUE_FAMILY_IGNORED;
}

struct PhysicalAdapter {
    VkPhysicalDevice device;
    VkPhysicalDeviceProperties properties;
    std::array<uint8_t, VK_UUID_SIZE> uuid;

    hotfish::AdapterInfo info() const {
        constexpr char hex[] = "0123456789abcdef";
        std::string identifier;
        identifier.reserve(36);
        for (size_t i = 0; i < uuid.size(); ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10)
                identifier.push_back('-');
            identifier.push_back(hex[uuid[i] >> 4]);
            identifier.push_back(hex[uuid[i] & 0x0f]);
        }
        VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 caps{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                       .pNext = properties.apiVersion >= VK_API_VERSION_1_2 ? &v12 : nullptr};
        vkGetPhysicalDeviceFeatures2(device, &caps);
        auto extensions = deviceExtensions(device);
        return {properties.deviceName, std::move(identifier), properties.vendorID, properties.deviceID,
                RayFeatures{}.supported(device, extensions),
                caps.features.multiDrawIndirect ? properties.limits.maxDrawIndirectCount : 1u,
                caps.features.drawIndirectFirstInstance != VK_FALSE,
                v12.drawIndirectCount != VK_FALSE, videoFamilyFor(device, extensions) != VK_QUEUE_FAMILY_IGNORED};
    }
};

static PhysicalAdapter describeAdapter(VkPhysicalDevice device) {
    VkPhysicalDeviceIDProperties id{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
    vkGetPhysicalDeviceProperties2(device, &properties);
    PhysicalAdapter adapter{device, properties.properties};
    std::ranges::copy(id.deviceUUID, adapter.uuid.begin());
    return adapter;
}

static std::vector<PhysicalAdapter> physicalAdapters(VkInstance instance, std::string_view requested = {}) {
    std::vector<VkPhysicalDevice> devices;
    VkResult result;
    do {
        uint32_t count = 0;
        guard_config("counting Vulkan devices", vkEnumeratePhysicalDevices(instance, &count, nullptr));
        devices.resize(count);
        if (!count)
            break;
        result = vkEnumeratePhysicalDevices(instance, &count, devices.data());
        guard_config("enumerating Vulkan devices", result);
        devices.resize(count);
    } while (result == VK_INCOMPLETE);

    std::vector<PhysicalAdapter> adapters;
    for (auto device : devices) {
        auto adapter = describeAdapter(device);
        if (requested.empty() || adapter.info().uuid == requested)
            adapters.push_back(std::move(adapter));
    }
    if (!requested.empty() && adapters.empty())
        throw std::invalid_argument("no Vulkan adapter with UUID " + std::string(requested));
    return adapters;
}

static VkFormat chooseDepthFormat(VkPhysicalDevice device) {
    VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM,
    };
    for (auto format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(device, format, &props);
        if ((props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0)
            return format;
    }
    return VK_FORMAT_UNDEFINED;
}

static bool createGraphicsDevice(IVulkanDevice& owner, VkInstance instance, VkPhysicalDevice device,
                                 std::span<const uint32_t> queueFamilies, bool presentation) {
    const auto availableExtensions = deviceExtensions(device);
    if (presentation && !hasExtension(availableExtensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME))
        return false;
    std::vector<const char*> extensions;
    if (presentation)
        extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (hasExtension(availableExtensions, portabilitySubset))
        extensions.push_back(portabilitySubset);
    const bool hasRobustness2 = hasExtension(availableExtensions, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
    const bool hasBarycentrics = hasExtension(availableExtensions, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    VkPhysicalDeviceRobustness2FeaturesEXT robustness{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
    };
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentrics{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
    };
    VkPhysicalDeviceVulkan12Features available12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    };
    if (hasRobustness2) {
        robustness.pNext = available12.pNext;
        available12.pNext = &robustness;
    }
    if (hasBarycentrics) {
        barycentrics.pNext = available12.pNext;
        available12.pNext = &barycentrics;
    }
    VkPhysicalDevice16BitStorageFeatures available16{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .pNext = &available12,
    };
    VkPhysicalDeviceSynchronization2Features sync{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, &available16};
    VkPhysicalDeviceFeatures2 available{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &sync,
    };
    vkGetPhysicalDeviceFeatures2(device, &available);
    if (!available12.timelineSemaphore)
        return false;

    auto atomicFloat = enableFloatAtomicAdd(device, availableExtensions, extensions);
    VkPhysicalDeviceVulkan12Features enabled12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = atomicFloat.shaderBufferFloat32AtomicAdd ? &atomicFloat : nullptr,
        .drawIndirectCount = available12.drawIndirectCount,
        .storageBuffer8BitAccess = available12.storageBuffer8BitAccess,
        .shaderFloat16 = available12.shaderFloat16,
        .shaderInt8 = available12.shaderInt8,
        .descriptorBindingPartiallyBound = available12.descriptorBindingPartiallyBound,
        .runtimeDescriptorArray = available12.runtimeDescriptorArray,
        .timelineSemaphore = VK_TRUE,
    };
    RayFeatures rays;
    const bool rayQuery = rays.enable(device, availableExtensions, extensions, enabled12.pNext,
                                      &enabled12.bufferDeviceAddress);
    if (robustness.nullDescriptor) {
        extensions.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
        robustness.robustBufferAccess2 = VK_FALSE;
        robustness.robustImageAccess2 = VK_FALSE;
        robustness.pNext = enabled12.pNext;
        enabled12.pNext = &robustness;
    }
    if (barycentrics.fragmentShaderBarycentric) {
        extensions.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
        barycentrics.pNext = enabled12.pNext;
        enabled12.pNext = &barycentrics;
    }
    VkExternalSemaphoreHandleTypeFlags cudaSemaphoreHandles = 0;
    bool externalMemoryEnabled = false;
#ifdef BUILD_CUDA_SUPPORT
#ifdef _WIN64
    constexpr auto externalMemory = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
    constexpr auto externalSemaphore = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
    constexpr VkExternalSemaphoreHandleTypeFlagBits handleTypes[] = {
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
    };
#else
    constexpr auto externalMemory = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    constexpr auto externalSemaphore = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
    constexpr VkExternalSemaphoreHandleTypeFlagBits handleTypes[] = {
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
#endif
    if (hasExtension(availableExtensions, externalMemory) && hasExtension(availableExtensions, externalSemaphore)) {
        extensions.push_back(externalMemory);
        extensions.push_back(externalSemaphore);
        externalMemoryEnabled = true;
        VkSemaphoreTypeCreateInfo timeline{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        };
        for (auto handleType : handleTypes) {
            VkPhysicalDeviceExternalSemaphoreInfo info{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
                .pNext = &timeline, .handleType = handleType,
            };
            VkExternalSemaphoreProperties caps{
                .sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES,
            };
            vkGetPhysicalDeviceExternalSemaphoreProperties(device, &info, &caps);
            if (caps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) {
                cudaSemaphoreHandles = handleType;
                break;
            }
        }
    }
#endif
    VkPhysicalDevice16BitStorageFeatures enabled16{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .pNext = &enabled12,
        .storageBuffer16BitAccess = available16.storageBuffer16BitAccess,
        .uniformAndStorageBuffer16BitAccess = available16.uniformAndStorageBuffer16BitAccess,
    };
    const VkPhysicalDeviceFeatures2 enabled{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &enabled16,
        .features = {
            .robustBufferAccess = available.features.robustBufferAccess,
            .multiDrawIndirect = available.features.multiDrawIndirect,
            .drawIndirectFirstInstance = available.features.drawIndirectFirstInstance,
            .samplerAnisotropy = available.features.samplerAnisotropy,
            .shaderSampledImageArrayDynamicIndexing = available.features.shaderSampledImageArrayDynamicIndexing,
            .shaderInt16 = available.features.shaderInt16,
        },
    };

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> properties(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, properties.data());
    const bool extraQueue = properties[queueFamilies.front()].queueCount > 1;
    const float priorities[] = {1.0f, 0.5f};
    std::vector<VkDeviceQueueCreateInfo> queueInfos;
    for (auto family : queueFamilies)
        queueInfos.push_back({.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                              .queueFamilyIndex = family,
                              .queueCount = extraQueue && family == queueFamilies.front() ? 2u : 1u,
                              .pQueuePriorities = priorities});
    uint32_t video = sync.synchronization2 ? videoFamilyFor(device, availableExtensions) : VK_QUEUE_FAMILY_IGNORED;
    const auto baseExtensions = extensions.size();
    const auto baseQueues = queueInfos.size();
    auto chain = enabled;
#if defined(VK_KHR_video_encode_h264)
    if (video != VK_QUEUE_FAMILY_IGNORED) {
        extensions.insert(extensions.end(), {VK_KHR_VIDEO_QUEUE_EXTENSION_NAME,
            VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME, VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME});
        if (std::find(queueFamilies.begin(), queueFamilies.end(), video) == queueFamilies.end())
            queueInfos.push_back({.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                .queueFamilyIndex = video, .queueCount = 1, .pQueuePriorities = priorities});
        sync.pNext = &enabled16;
        chain.pNext = &sync;
    }
#endif
    VkDeviceCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &chain,
        .queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size()),
        .pQueueCreateInfos = queueInfos.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data(),
    };
    VkDevice logical;
    auto result = vkCreateDevice(device, &createInfo, nullptr, &logical);
    if (result != VK_SUCCESS && video != VK_QUEUE_FAMILY_IGNORED) {
        // Optional video features must never prevent normal rendering.
        createInfo.pNext = &enabled;
        createInfo.enabledExtensionCount = uint32_t(baseExtensions);
        createInfo.queueCreateInfoCount = uint32_t(baseQueues);
        video = VK_QUEUE_FAMILY_IGNORED;
        result = vkCreateDevice(device, &createInfo, nullptr, &logical);
    }
    if (result == VK_ERROR_FEATURE_NOT_PRESENT || result == VK_ERROR_EXTENSION_NOT_PRESENT ||
        result == VK_ERROR_INITIALIZATION_FAILED)
        return false;
    guard_config("creating graphics device", result);
    owner.vkDevice = logical;
    owner.videoFamily = video;
    owner.videoInstance = instance;
    if (video != VK_QUEUE_FAMILY_IGNORED)
        vkGetDeviceQueue(logical, video, 0, &owner.videoQueue);
    if (extraQueue)
        vkGetDeviceQueue(logical, queueFamilies.front(), 1, &owner.uploadQueue);
    owner.features = {
        .rayQuery = rayQuery,
        .multiDrawIndirect = enabled.features.multiDrawIndirect != VK_FALSE,
        .drawIndirectCount = enabled12.drawIndirectCount != VK_FALSE,
        .samplerAnisotropy = enabled.features.samplerAnisotropy != VK_FALSE,
        .nullDescriptor = robustness.nullDescriptor != VK_FALSE,
        .runtimeDescriptorArray = enabled12.runtimeDescriptorArray != VK_FALSE,
        .sampledImageArrayDynamicIndexing = enabled.features.shaderSampledImageArrayDynamicIndexing != VK_FALSE,
        .fragmentShaderBarycentric = barycentrics.fragmentShaderBarycentric != VK_FALSE,
        .storageBuffer16BitAccess = enabled16.storageBuffer16BitAccess != VK_FALSE,
        .storageBuffer8BitAccess = enabled12.storageBuffer8BitAccess != VK_FALSE,
        .storageBufferFloat32AtomicAdd = atomicFloat.shaderBufferFloat32AtomicAdd != VK_FALSE,
        .externalMemory = externalMemoryEnabled,
        .cudaSemaphoreHandles = cudaSemaphoreHandles,
    };
    return true;
}

class VulkanWindow : public BaseResourceGroup<IVulkanWindow> {
public:
    VulkanWindow(const char* title, int desiredWidth, int desiredHeight, hotfish::WindowCreateFlags flags,
                 std::string_view adapter, std::string_view appId) :
        BaseResourceGroup(this), fullscreen((flags & hotfish::fullscreenWindow) != 0) {
        ltrace();
        try {
            initVulkan(title, desiredWidth, desiredHeight, flags, appId);
            pickPhysicalDevice(adapter);
            createAllocator();
        } catch (...) {
            IResourceOwner::dispose();
            for (auto dc : dcPool)
                delete dc;
            throw;
        }
    }

    virtual ~VulkanWindow()
    {
        ltrace();
        if (!disposed()) {
            closeRecorders();
            waitDeviceIdle();
            static_cast<IResourceOwner*>(this)->dispose();
        }
        for (auto dc : dcPool) delete dc;
    }

    bool shouldClose() override {
        return disposed() || glfwWindowShouldClose(window);
    }

    void pollEvents() override {
        glfwPollEvents();
        if (fileDrag) fileDrag->poll();
        dscroll = scroll;
        scroll = {};
        inputFrame.clear();
        inputPending.swap(inputFrame);
        pointerFrame.clear();
        for (const auto& event : inputFrame)
            if (const auto* pointer = std::get_if<hotfish::PointerEvent>(&event.data);
                pointer && pointer->type != hotfish::PointerEvent::Type::move)
                pointerFrame.push_back(*pointer);
        for (auto dc : dcPool)
            dc->collectCompleted();
        _collectSubmissions(*this);
    }

    void close() override {
        if (disposed())
            return;
        closeRecorders();
        waitDeviceIdle();
        static_cast<IResourceOwner*>(this)->dispose();
    }

    bool beginFileDrag(std::span<const std::filesystem::path> paths) override {
        ensureValidState();
        if (paths.empty()) throw std::invalid_argument("a file drag requires at least one path");
        if (!primaryGesture || cursorMode() == hotfish::lockedCursor) return false;
        std::vector<std::filesystem::path> absolute;
        absolute.reserve(paths.size());
        for (const auto& path : paths) {
            if (path.empty() || path.native().find(std::filesystem::path::value_type{}) != path.native().npos ||
                !std::filesystem::exists(path))
                throw std::invalid_argument("a file drag requires existing file or directory paths");
            absolute.push_back(std::filesystem::absolute(path));
        }
        const auto at = pointerEventPosition();
        // A native drag loop may deliver button and focus events before begin returns.
        dragTookPointer = true;
        try {
            if (!fileDrag->begin(absolute, at.x, at.y)) {
                dragTookPointer = false;
                return false;
            }
        } catch (...) {
            dragTookPointer = false;
            throw;
        }
        primaryGesture = false;
        queueInput(hotfish::PointerEvent{hotfish::PointerEvent::Type::cancel, at});
        return true;
    }

    bool rawMouseMotion(bool on = true) override {
        if (!glfwRawMouseMotionSupported())
            return false;
        glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, on ? GLFW_TRUE : GLFW_FALSE);
        return true;
    }

    hotfish::CursorMode cursorMode() override {
        return hotfish::CursorMode(glfwGetInputMode(window, GLFW_CURSOR));
    }

    hotfish::CursorMode cursorMode(hotfish::CursorMode mode) override {
        auto oldMode = hotfish::CursorMode(glfwGetInputMode(window, GLFW_CURSOR));
        if (mode == oldMode) return oldMode;
        cursorEventPosition.reset();
        if (mode == hotfish::lockedCursor)
            cursorBeforeLock = mousePosition();
        glfwSetInputMode(window, GLFW_CURSOR, mode);
        if (oldMode == hotfish::lockedCursor)
            restoreCursorAfterLock();
        return oldMode;
    }

    hotfish::WindowCoordinate mousePosition() override {
        hotfish::WindowCoordinate result {};
        glfwGetCursorPos(window, &result.x, &result.y);
        return result;
    }
    
    hotfish::MouseButtonState mouseButtons() override {
        hotfish::MouseButtonState state {};
        if (!dragTookPointer && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS)
            state |= hotfish::MouseButtonState::LEFT_PRESSED;
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS)
            state |= hotfish::MouseButtonState::RIGHT_PRESSED;
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS)
            state |= hotfish::MouseButtonState::MIDDLE_PRESSED;
        return state;
    }

    std::span<const hotfish::PointerEvent> pointerEvents() const override {
        return pointerFrame;
    }

    std::span<const hotfish::WindowInputEvent> inputEvents() const override { return inputFrame; }

    std::string clipboardText() const override {
        const auto* text = glfwGetClipboardString(window);
        return text ? text : "";
    }

    void setClipboardText(std::string_view text) override {
        glfwSetClipboardString(window, std::string(text).c_str());
    }

    hotfish::KeyboardModifierState keyboardModifiers() override {
        hotfish::KeyboardModifierState state {};
        if (glfwGetKey(this->window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
            glfwGetKey(this->window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS)
            state |= hotfish::KeyboardModifierState::SHIFT_PRESSED;
        return state;
    }

    hotfish::WindowCoordinate deltaScroll() override {
        return dscroll;
    }

    int maxMultisampleLevel() override {
        VkSampleCountFlags counts =
            deviceProperties.limits.framebufferColorSampleCounts &
            deviceProperties.limits.framebufferDepthSampleCounts;
        if (counts & VK_SAMPLE_COUNT_64_BIT) return 6;
        if (counts & VK_SAMPLE_COUNT_32_BIT) return 5;
        if (counts & VK_SAMPLE_COUNT_16_BIT) return 4;
        if (counts & VK_SAMPLE_COUNT_8_BIT) return 3;
        if (counts & VK_SAMPLE_COUNT_4_BIT) return 2;
        if (counts & VK_SAMPLE_COUNT_2_BIT) return 1;
        return 0;
    }

    int swapchainSize() override {
        return swapchain()->size();
    }

    hotfish::DrawContext* drawContext() override {
        ftrace();
        ensureValidState();
        if (firstShow) {
            glfwShowWindow(window);
            firstShow = false;
        }
        auto dc = dcPool[dcIndex];
        ensureValidSwapchain();
        while (!dc->beginRecording(currentSwapchain)) {
            glfwPollEvents();
            if (shouldClose())
                throw std::runtime_error("window closed while acquiring a swapchain image");
            recreateSwapchain();
        }
        ++dcIndex;
        if (dcIndex >= dcPool.size())
            dcIndex = 0;
        return dc;
    }

    const hotfish::ResourceGroup* parent() const override {
        return nullptr;
    }

    //void outputPipeline(std::shared_ptr<hotfish::Pipeline> pipeline) override {
    //    this->renderPipeline = std::dynamic_pointer_cast<IVulkanPipeline>(pipeline);
    //    createFramebuffers(this->renderPipeline->vkRenderPass());
    //}

    uint8_t* vkDeviceUUID() override { return deviceUUID; }
    VkPhysicalDevice vkPhysicalDevice() const override { return physicalDevice; }
    uint32_t vkGraphicsQueueFamily() const override { return queueIndices.graphicsFamily.value(); }
    void requireNoActiveFrame() const override {
        if (std::ranges::any_of(dcPool, [](auto* frame) { return frame && frame->isRecording(); }))
            throw std::logic_error("finish recording active frames before handing off a buffer");
    }
    VkSurfaceKHR vkSurface() override { return surface; }
    const QueueFamilyIndices& vkQueueIndices() override { return queueIndices; }
    VkQueue vkGraphicsQueue() override { return graphicsQueue; }
    bool supportsCompute() const override { return queueIndices.graphicsSupportsCompute; }
    VkCommandPool vkCommandPool() override { return gfxCmdPool; }
    VkQueue vkPresentQueue() override { return presentQueue; }
    VkPhysicalDeviceProperties* vkDeviceProperties() override { return &deviceProperties; }
    VkFormat preferredDepthFormat() override { return depthFormat; }

    GLFWwindow* glfwWindow() const { return window; }
    bool isFullscreen() const { return fullscreen; }

    virtual hotfish::Size2D windowSize() override {
        hotfish::Size2D size;
        glfwGetWindowSize(window, &size.width, &size.height);
        return size;
    }

    virtual void waitIdle() override {
        ensureValidState();
        guard_config("waiting for the window device", waitDeviceIdle());
        for (auto dc : dcPool)
            dc->collectCompleted();
        _retireSubmissions(*this);
    }

    void dispatch(const hotfish::ComputeDispatch& command) override {
        dispatchBatch({&command, 1});
    }

    void dispatchBatch(std::span<const hotfish::ComputeDispatch> commands) override {
        submitCompute(commands)->wait();
        _collectSubmissions(*this);
    }

    std::shared_ptr<hotfish::ComputeSubmission> submitCompute(
        std::span<const hotfish::ComputeDispatch> commands) override {
        return submitComputeBatch({commands});
    }

    std::shared_ptr<hotfish::ComputeSubmission> submitComputeBatch(ComputeBatch batch) override {
        ensureValidState();
        return _submitCompute(*this, batch);
    }
    virtual hotfish::CudaDevice* cudaDevice() override {
        if (cudaSupport == nullptr) {
            cudaSupport = _findCudaDevice(this);
        }
        return cudaSupport;
    }

    const SwapchainSupportDetails& vkSwapchainSupport() override {
        return swapchainSupport;
    }

    ISwapchain* swapchain() override {
        if (disposed())
            throw std::runtime_error("window is disposed, cannot use swapchain");
        return currentSwapchain.get();
    }

    int frameSlotCount() override {
        return dcPool.size();
    }

    void invalidateSwapchain(VkResult reason) override {
        if (swapchainStatus != VK_ERROR_OUT_OF_DATE_KHR)
            swapchainStatus = reason;
    }

    void presentationCompleted(int generation) override {
        // Reacquiring and waiting on a previously presented image proves that
        // this generation has finished a present and replaced the retired ones.
        std::erase_if(retiredSwapchains, [generation](const auto& retired) {
            return retired->id < generation;
        });
    }

    AllocationManager* allocMgr() const override {
        return allocator.get();
    }

protected:
    void dispose(bool disposing) override {
        ltrace();
        _retireSubmissions(*this);
        for (auto dc : dcPool)
            if (dc)
                dc->dispose();
        closeResources();
        retiredSwapchains.clear();
        currentSwapchain.reset();
        allocator.reset();
        if (vkDevice) {
            transientDescriptors.clear();
            vkDestroyCommandPool(vkDevice, gfxCmdPool, nullptr);
            vkDestroyDevice(vkDevice, nullptr);
        }
        if (vulkan) {
            vkDestroySurfaceKHR(vulkan, surface, nullptr);
            vkDestroyInstance(vulkan, nullptr);
        }
        fileDrag.reset();
        if (window)
            glfwDestroyWindow(window);
        if (glfwInitialized)
            glfwTerminate();
    }

private:
    GLFWwindow* window = nullptr;
    const bool fullscreen;
    std::unique_ptr<hotfish::platform::FileDrag> fileDrag;
    bool primaryGesture = false;
    bool dragTookPointer = false;
    VkInstance vulkan = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties deviceProperties;
    uint8_t deviceUUID[VK_UUID_SIZE];
    std::unique_ptr<AllocationManager> allocator;
    QueueFamilyIndices queueIndices;
    VkQueue graphicsQueue;
    VkQueue presentQueue;
    SwapchainSupportDetails swapchainSupport;
    std::shared_ptr<ISwapchain> currentSwapchain;
    std::vector<std::shared_ptr<ISwapchain>> retiredSwapchains;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkCommandPool gfxCmdPool = VK_NULL_HANDLE;
    std::vector<IDrawContext*> dcPool;
    int dcIndex;
    VkFormat depthFormat;
    using ResizeClock = std::chrono::steady_clock;
    ResizeClock::time_point resizeDeadline{};
    VkResult swapchainStatus = VK_SUCCESS;
    hotfish::Size2D swapchainFramebufferSize {};
    ICudaDevice* cudaSupport = nullptr;
    bool firstShow = true;
    bool glfwInitialized = false;
    hotfish::WindowCoordinate scroll, dscroll;
    std::optional<hotfish::WindowCoordinate> cursorEventPosition;
    std::optional<hotfish::WindowCoordinate> cursorBeforeLock;

    void restoreCursorAfterLock() {
        if (!cursorBeforeLock || !glfwGetWindowAttrib(window, GLFW_FOCUSED)) return;
        const auto at = *cursorBeforeLock;
        glfwSetCursorPos(window, at.x, at.y);
        cursorEventPosition = at;
        cursorBeforeLock.reset();
    }

    std::vector<hotfish::PointerEvent> pointerFrame;
    std::vector<hotfish::WindowInputEvent> inputPending, inputFrame;
    std::uint64_t inputSequence = 0;

    void initVulkan(const char* title, int desiredWidth, int desiredHeight,
                    hotfish::WindowCreateFlags flags, std::string_view appId) {
        // GLFW stores this hint in a 256-byte buffer. A truncated ID would select the wrong desktop entry.
        if (appId.size() > 255 || appId.find('\0') != std::string_view::npos)
            throw std::invalid_argument("application ID must fit in 255 bytes and contain no null bytes");
        glfwInitVulkanLoader(vkGetInstanceProcAddr);
        if (!glfwInit())
            throw std::runtime_error("failed to initialize GLFW");
        glfwInitialized = true;
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_AUTO_ICONIFY, GLFW_FALSE);
        int width = desiredWidth;
        int height = desiredHeight;
        int x = GLFW_ANY_POSITION, y = GLFW_ANY_POSITION;
        GLFWmonitor* fullscreenMonitor = nullptr;
        glfwWindowHint(GLFW_DECORATED, fullscreen ? GLFW_FALSE : GLFW_TRUE);
        glfwWindowHint(GLFW_SCALE_TO_MONITOR, !fullscreen && (flags & hotfish::unscaledDPI) == 0);
        if (fullscreen) {
            auto* monitor = glfwGetPrimaryMonitor();
            if (!monitor)
                throw std::runtime_error("no monitor available for fullscreen");
            auto mode = glfwGetVideoMode(monitor);
            if (!mode)
                throw std::runtime_error("failed to query fullscreen video mode");
            width = mode->width;
            height = mode->height;
            // Wayland delegates placement to the compositor. Elsewhere use an ordinary
            // borderless window at the display bounds so it participates in normal stacking.
            if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND)
                fullscreenMonitor = monitor;
            else
                glfwGetMonitorPos(monitor, &x, &y);
        }
        glfwWindowHint(GLFW_POSITION_X, x);
        glfwWindowHint(GLFW_POSITION_Y, y);
        glfwWindowHintString(GLFW_WAYLAND_APP_ID, std::string(appId).c_str());
        this->window = glfwCreateWindow(width, height, title, fullscreenMonitor, nullptr);
        if (!this->window)
            throw std::runtime_error("failed to create GLFW window");
        fileDrag = hotfish::platform::createFileDrag(window);
        glfwSetWindowUserPointer(this->window, this);
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* window, int, int) {
            auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
            self->resizeDeadline = ResizeClock::now() + std::chrono::milliseconds(120);
        });
        glfwSetScrollCallback(this->window, scrollCallback);
        glfwSetDropCallback(this->window, dropCallback);
        glfwSetKeyCallback(this->window, keyCallback);
        glfwSetCharCallback(this->window, charCallback);
        glfwSetMouseButtonCallback(this->window, mouseButtonCallback);
        glfwSetCursorPosCallback(this->window, cursorPositionCallback);
        glfwSetWindowPosCallback(this->window, [](GLFWwindow* window, int, int) {
            static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window))->cursorEventPosition.reset();
        });
        glfwSetWindowFocusCallback(this->window, focusCallback);
        scroll = dscroll = {};

        uint32_t extensionCount = 0;
        auto extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
        vulkan = createInstance(title, (flags & hotfish::validationEnabled) != 0,
                                {extensions, extensionCount});
        if (glfwCreateWindowSurface(this->vulkan, this->window, nullptr, &this->surface) != VK_SUCCESS)
            throw std::runtime_error("failed to create window surface");
    }

    static int devicePreference(VkPhysicalDeviceType type) {
        switch (type) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: return 0;
            default: return 1;
        }
    }

    void pickPhysicalDevice(std::string_view adapter) {
        auto candidates = physicalAdapters(vulkan, adapter);
        if (candidates.empty())
            throw std::runtime_error("failed to find GPUs with Vulkan support!");
        std::ranges::stable_sort(candidates, std::greater<>{}, [](const PhysicalAdapter& candidate) {
            return devicePreference(candidate.properties.deviceType);
        });
        for (const auto& candidate : candidates) {
            if (tryCreateDevice(candidate.device, candidate.properties)) {
                std::ranges::copy(candidate.uuid, deviceUUID);
                break;
            }
        }
        if (physicalDevice == VK_NULL_HANDLE) {
            if (!adapter.empty())
                throw std::runtime_error("Vulkan adapter " + std::string(adapter) + " cannot render to this window");
            throw std::runtime_error("no suitable devices found");
        }

        vkGetDeviceQueue(vkDevice, queueIndices.graphicsFamily.value(), 0, &graphicsQueue);
        vkGetDeviceQueue(vkDevice, queueIndices.presentFamily.value(), 0, &presentQueue);
        recreateSwapchain();

        const VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = queueIndices.graphicsFamily.value(),
        };
        guard_config("creating window command pool", vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &gfxCmdPool));

        const auto& capabilities = swapchainSupport.capabilities;
        const auto maxFrames = capabilities.maxImageCount ? capabilities.maxImageCount : 3u;
        const auto frameCount = std::max(std::min(maxFrames, 3u), capabilities.minImageCount);
        dcPool.resize(frameCount);
        for (uint32_t i = 0; i < frameCount; ++i) {
            dcPool[i] = _newDrawContext(this, gfxCmdPool);
            dcPool[i]->slotIndex = i;
        }
        dcIndex = 0;
    }

    bool tryCreateDevice(VkPhysicalDevice device, const VkPhysicalDeviceProperties& properties) {
        if (properties.apiVersion < VK_API_VERSION_1_3)
            return false;
        auto indices = findQueueFamilies(device);
        if (!indices.isComplete())
            return false;
        const auto support = querySwapchainSupport(device);
        const auto depth = chooseDepthFormat(device);
        if (support.formats.empty() || support.presentModes.empty() || depth == VK_FORMAT_UNDEFINED)
            return false;
        const std::array families{indices.graphicsFamily.value(), indices.presentFamily.value()};
        const auto count = indices.graphicsFamily == indices.presentFamily ? 1 : 2;
        if (!createGraphicsDevice(*this, vulkan, device, std::span(families).first(count), true))
            return false;
        physicalDevice = device;
        deviceProperties = properties;
        queueIndices = indices;
        depthFormat = depth;
        return true;
    }

    SwapchainSupportDetails querySwapchainSupport(VkPhysicalDevice device) {
        SwapchainSupportDetails details{};
        guard_config("querying window surface capabilities",
                     vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &details.capabilities));
        uint32_t formatCount = 0;
        guard_config("counting window surface formats",
                     vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, nullptr));
        if (formatCount != 0) {
            details.formats.resize(formatCount);
            guard_config("querying window surface formats",
                         vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, details.formats.data()));
            details.formats.resize(formatCount);
        }
        uint32_t presentModeCount = 0;
        guard_config("counting window presentation modes",
                     vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, nullptr));
        if (presentModeCount != 0) {
            details.presentModes.resize(presentModeCount);
            guard_config("querying window presentation modes",
                         vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, details.presentModes.data()));
            details.presentModes.resize(presentModeCount);
        }
        return details;
    }

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device) {
        QueueFamilyIndices indices;

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);

        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());    
        std::optional<uint32_t> graphicsPresentFamily;
        for (uint32_t i = 0; i < queueFamilyCount; ++i) {
            const auto& queueFamily = queueFamilies[i];
            const bool graphics = queueFamily.queueFlags & VK_QUEUE_GRAPHICS_BIT;
            const bool compute = queueFamily.queueFlags & VK_QUEUE_COMPUTE_BIT;
            VkBool32 presentSupport = false;
            guard_config("querying window presentation support",
                         vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface, &presentSupport));
            // Prefer one queue for graphics, compute, and presentation when available.
            if (graphics && presentSupport && compute)
                return {.graphicsFamily = i, .presentFamily = i, .graphicsSupportsCompute = true};
            if (graphics && (compute || !indices.graphicsSupportsCompute)) {
                indices.graphicsFamily = i;
                indices.graphicsSupportsCompute = compute;
            }
            if (presentSupport) {
                indices.presentFamily = i;
                if (graphics)
                    graphicsPresentFamily = i;
            }
        }
        if (!indices.graphicsSupportsCompute && graphicsPresentFamily) {
            indices.graphicsFamily = graphicsPresentFamily;
            indices.presentFamily = graphicsPresentFamily;
        }
        return indices;
    }

    void ensureValidSwapchain() {
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        if (!currentSwapchain || swapchainStatus == VK_ERROR_OUT_OF_DATE_KHR || width == 0 || height == 0) {
            recreateSwapchain();
        } else if ((swapchainStatus == VK_SUBOPTIMAL_KHR ||
                    swapchainFramebufferSize != hotfish::Size2D{width, height}) &&
                   ResizeClock::now() >= resizeDeadline) {
            recreateSwapchain();
        }
    }

    void recreateSwapchain() {
        ltrace();
        if (std::any_of(dcPool.begin(), dcPool.end(), [](auto dc) { return dc && dc->isRecording(); }))
            throw std::logic_error("finish recording active frames before recreating the swapchain");
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        // If acquisition or presentation requires new images mid-drag, collect
        // size events before allocating, but let a long drag make progress.
        const auto maxWait = ResizeClock::now() + std::chrono::milliseconds(500);
        for (;;) {
            const auto remaining = std::min(resizeDeadline, maxWait) - ResizeClock::now();
            if (width && height && (!currentSwapchain || remaining <= ResizeClock::duration::zero()))
                break;
            if (glfwWindowShouldClose(window))
                throw std::runtime_error("window closed while waiting for a drawable framebuffer");
            if (width == 0 || height == 0)
                glfwWaitEvents();
            else
                glfwWaitEventsTimeout(std::chrono::duration<double>(remaining).count());
            glfwGetFramebufferSize(window, &width, &height);
        }
        swapchainSupport = querySwapchainSupport(physicalDevice);
        guard_config("waiting for the device before recreating the swapchain", waitDeviceIdle());
        for (auto dc : dcPool)
            dc->collectCompleted();
        auto* oldSwapchain = currentSwapchain.get();
        if (currentSwapchain)
            retiredSwapchains.emplace_back(std::move(currentSwapchain));
        currentSwapchain.reset(_newSwapchain(this, width, height, oldSwapchain));
        swapchainFramebufferSize = {width, height};
        swapchainStatus = VK_SUCCESS;
    }

    void createAllocator() {
        allocator = std::unique_ptr<AllocationManager>(new AllocationManager(
            vulkan, *this));
    }

    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        self->scroll.x += xoffset;
        self->scroll.y += yoffset;
        self->queueInput(hotfish::ScrollEvent{self->pointerEventPosition(), {xoffset, yoffset}});
    }

    static void dropCallback(GLFWwindow* window, int count, const char** paths) {
        if (count == 0) return;
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        self->queueInput(hotfish::FileDropEvent{std::vector<std::string>(paths, paths + count)});
    }

    void queueInput(hotfish::WindowInputEvent::Data event) {
        inputPending.push_back({++inputSequence, std::move(event)});
    }

    static void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
            self->primaryGesture = false;
            self->fileDrag->cancel();
        }
        self->queueInput(hotfish::KeyEvent{static_cast<hotfish::Key>(key), scancode,
                                           static_cast<hotfish::KeyAction>(action), hotfish::KeyboardModifierState(mods)});
    }

    static void charCallback(GLFWwindow* window, unsigned int codepoint) {
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        self->queueInput(static_cast<char32_t>(codepoint));
    }

    hotfish::WindowCoordinate pointerEventPosition() {
        // On X11, querying the cursor can see motion that GLFW has yet to deliver.
        return cursorEventPosition ? *cursorEventPosition : mousePosition();
    }

    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int) {
        if (button != GLFW_MOUSE_BUTTON_LEFT)
            return;
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        const bool wasPressed = std::exchange(self->primaryGesture, action == GLFW_PRESS);
        if (self->primaryGesture) {
            self->dragTookPointer = false;
            self->fileDrag->press();
        } else {
            self->fileDrag->release();
            // GLFW can synthesize a release after focus loss. A cancelled
            // gesture, including a native file drag, has already ended.
            if (std::exchange(self->dragTookPointer, false) || !wasPressed) return;
        }
        using Type = hotfish::PointerEvent::Type;
        self->queueInput(hotfish::PointerEvent{
            action == GLFW_PRESS ? Type::press : Type::release, self->pointerEventPosition()});
    }

    static void cursorPositionCallback(GLFWwindow* window, double x, double y) {
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        const hotfish::WindowCoordinate position{x, y};
        self->cursorEventPosition = position;
        self->fileDrag->move(x, y);
        if (self->dragTookPointer || glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) != GLFW_PRESS)
            return;
        self->queueInput(hotfish::PointerEvent{hotfish::PointerEvent::Type::move, position});
    }

    static void focusCallback(GLFWwindow* window, int focused) {
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        if (focused) {
            if (self->cursorMode() != hotfish::lockedCursor) self->restoreCursorAfterLock();
        } else {
            self->cursorEventPosition.reset();
            self->primaryGesture = false;
            self->fileDrag->cancel();
            if (!self->dragTookPointer)
                self->queueInput(hotfish::PointerEvent{hotfish::PointerEvent::Type::cancel, {}});
        }
    }
};

class HeadlessDevice final : public BaseResourceGroup<hotfish::Device>, public IVulkanDevice {
public:
    HeadlessDevice(bool validation, bool graphics, std::string_view adapter)
        : BaseResourceGroup(this), graphics(graphics) {
        try {
            instance = createInstance(graphics ? "Hotfish offscreen" : "Hotfish compute", validation);
            for (const auto& candidate : physicalAdapters(instance, adapter)) {
                if (initialize(candidate))
                    return;
            }
            if (!adapter.empty())
                throw std::runtime_error("Vulkan adapter " + std::string(adapter) +
                                         (graphics ? " cannot run graphics and compute" : " cannot run compute"));
            throw hotfish::feature_not_available(graphics ? "no Vulkan graphics and compute device found"
                                                          : "no Vulkan compute device found", VK_ERROR_FEATURE_NOT_PRESENT);
        } catch (...) {
            IResourceOwner::dispose();
            throw;
        }
    }

    ~HeadlessDevice() override {
        closeRecorders();
        waitDeviceIdle();
        IResourceOwner::dispose();
    }

    const hotfish::ResourceGroup* parent() const override { return nullptr; }
    AllocationManager* allocMgr() const override { return allocator.get(); }
    VkPhysicalDeviceProperties* vkDeviceProperties() override { return &properties; }
    VkQueue vkGraphicsQueue() override { return queue; }
    VkCommandPool vkCommandPool() override { return pool; }
    VkPhysicalDevice vkPhysicalDevice() const override { return physicalDevice; }
    uint32_t vkGraphicsQueueFamily() const override { return queueFamily; }
    bool supportsGraphics() const override { return graphics; }
    VkFormat preferredDepthFormat() override { return depthFormat; }
    int frameSlotCount() override { return static_cast<int>(frames.size()); }

    hotfish::DrawContext* drawContext() override {
        ensureValidState();
        if (frames.empty())
            throw std::logic_error("graphics frames require a graphics-capable device");
        auto& frame = frames[nextFrame];
        frame->beginRecording(nullptr);
        nextFrame = (nextFrame + 1) % frames.size();
        return frame.get();
    }

    void requireNoActiveFrame() const override {
        if (std::ranges::any_of(frames, [](const auto& frame) { return frame->isRecording(); }))
            throw std::logic_error("finish recording active frames before handing off a buffer");
    }

    void dispatch(const hotfish::ComputeDispatch& command) override {
        dispatchBatch({&command, 1});
    }

    void dispatchBatch(std::span<const hotfish::ComputeDispatch> commands) override {
        submitCompute(commands)->wait();
        _collectSubmissions(*this);
    }

    std::shared_ptr<hotfish::ComputeSubmission> submitCompute(
        std::span<const hotfish::ComputeDispatch> commands) override {
        return submitComputeBatch({commands});
    }

    std::shared_ptr<hotfish::ComputeSubmission> submitComputeBatch(ComputeBatch batch) override {
        ensureValidState();
        return _submitCompute(*this, batch);
    }

    void waitIdle() override {
        ensureValidState();
        guard_config("waiting for the headless device", waitDeviceIdle());
        for (const auto& frame : frames)
            frame->collectCompleted();
        _retireSubmissions(*this);
    }

private:
    const bool graphics;
    VkInstance instance = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkPhysicalDeviceProperties properties{};
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    std::unique_ptr<AllocationManager> allocator;
    std::vector<std::unique_ptr<IDrawContext>> frames;
    size_t nextFrame = 0;

    bool initialize(const PhysicalAdapter& candidate) {
        const auto physical = candidate.device;
        if (candidate.properties.apiVersion < VK_API_VERSION_1_3)
            return false;
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
        const VkQueueFlags required = graphics ? VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT;
        auto family = std::ranges::find_if(queues, [required](const auto& candidate) {
            return (candidate.queueFlags & required) == required;
        });
        if (family == queues.end())
            return false;
        const auto index = static_cast<uint32_t>(family - queues.begin());
        if (graphics) {
            depthFormat = chooseDepthFormat(physical);
            if (depthFormat == VK_FORMAT_UNDEFINED || !createGraphicsDevice(*this, instance, physical, std::span(&index, 1), false))
                return false;
        } else if (!createComputeDevice(physical, index, family->queueCount > 1)) {
            return false;
        }
        physicalDevice = physical;
        properties = candidate.properties;
        queueFamily = index;
        vkGetDeviceQueue(vkDevice, index, 0, &queue);
        VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = graphics ? VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT : VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = index,
        };
        guard_config("creating the headless command pool", vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &pool));
        allocator = std::make_unique<AllocationManager>(instance, *this);
        if (graphics) {
            constexpr uint32_t frameSlots = 2;
            frames.reserve(frameSlots);
            for (uint32_t slot = 0; slot < frameSlots; ++slot) {
                auto frame = std::unique_ptr<IDrawContext>(_newDrawContext(this, pool));
                frame->slotIndex = slot;
                frames.push_back(std::move(frame));
            }
        }
        return true;
    }

    bool createComputeDevice(VkPhysicalDevice physical, uint32_t index, bool extraQueue) {
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        };
        VkPhysicalDevice8BitStorageFeatures storage8{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, .pNext = &timeline,
        };
        VkPhysicalDevice16BitStorageFeatures storage16{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &storage8,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &storage16,
        };
        vkGetPhysicalDeviceFeatures2(physical, &features);
        if (!timeline.timelineSemaphore)
            return false;
        // Narrow tensors only need the storage features. Their calculations use 32-bit values.
        VkPhysicalDevice8BitStorageFeatures enabled8{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, .pNext = &timeline,
            .storageBuffer8BitAccess = storage8.storageBuffer8BitAccess,
        };
        const VkPhysicalDevice16BitStorageFeatures enabled16{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &enabled8,
            .storageBuffer16BitAccess = storage16.storageBuffer16BitAccess,
        };

        const auto availableExtensions = deviceExtensions(physical);
        std::vector<const char*> extensions;
        auto atomicFloat = enableFloatAtomicAdd(physical, availableExtensions, extensions);
        timeline.pNext = atomicFloat.shaderBufferFloat32AtomicAdd ? &atomicFloat : nullptr;
        RayFeatures rays;
        this->features.rayQuery = rays.enable(physical, availableExtensions, extensions, timeline.pNext);
        if (hasExtension(availableExtensions, portabilitySubset))
            extensions.push_back(portabilitySubset);
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
        for (const auto* name : {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME})
            if (hasExtension(availableExtensions, name))
                extensions.push_back(name);
#endif
        const float priorities[] = {1.0f, 0.5f};
        VkDeviceQueueCreateInfo queueInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = index, .queueCount = extraQueue ? 2u : 1u, .pQueuePriorities = priorities,
        };
        VkDeviceCreateInfo deviceInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &enabled16,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &queueInfo,
            .enabledExtensionCount = static_cast<uint32_t>(extensions.size()), .ppEnabledExtensionNames = extensions.data(),
        };
        guard_config("creating the compute device", vkCreateDevice(physical, &deviceInfo, nullptr, &vkDevice));
        if (extraQueue)
            vkGetDeviceQueue(vkDevice, index, 1, &uploadQueue);
        this->features.storageBuffer16BitAccess = enabled16.storageBuffer16BitAccess != VK_FALSE;
        this->features.storageBuffer8BitAccess = enabled8.storageBuffer8BitAccess != VK_FALSE;
        this->features.storageBufferFloat32AtomicAdd = atomicFloat.shaderBufferFloat32AtomicAdd != VK_FALSE;
        this->features.externalMemory = std::ranges::any_of(extensions, [](const char* name) {
            return std::string_view(name) == VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
        });
        return true;
    }

    void dispose(bool) override {
        _retireSubmissions(*this);
        frames.clear();
        closeResources();
        allocator.reset();
        if (vkDevice) {
            transientDescriptors.clear();
            vkDestroyCommandPool(vkDevice, pool, nullptr);
            vkDestroyDevice(vkDevice, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
};

namespace hotfish {
std::unique_ptr<Device> Device::create(bool validation) {
    return create(validation, false);
}

std::unique_ptr<Device> Device::create(bool validation, bool graphics) {
    return create(validation, graphics, {});
}

std::unique_ptr<Device> Device::create(bool validation, bool graphics, std::string_view adapter) {
    return std::make_unique<HeadlessDevice>(validation, graphics, adapter);
}

std::vector<AdapterInfo> Device::adapters() {
    const auto instance = createInstance("Hotfish adapter discovery", false);
    DisposalGuard cleanup;
    cleanup.guard([instance] { vkDestroyInstance(instance, nullptr); });
    std::vector<AdapterInfo> adapters;
    for (const auto& candidate : physicalAdapters(instance))
        adapters.push_back(candidate.info());
    return adapters;
}

AdapterInfo Device::adapter() const {
    return describeAdapter(dynamic_cast<const IVulkanDevice&>(*this).vkPhysicalDevice()).info();
}

CudaSharingInfo Device::cudaSharing() const {
    const auto& device = dynamic_cast<const IVulkanDevice&>(*this);
    try {
        return {_cudaSharingDevice(device, _vkBufferUsage(BufferUsage{} | BufferUsageFlag::CudaShared)), {}};
    } catch (const std::runtime_error& error) {
        return {std::nullopt, error.what()};
    }
}

static GLFWwindow* liveWindow(Window& window) {
    auto& native = dynamic_cast<VulkanWindow&>(window);
    native.ensureValidState();
    return native.glfwWindow();
}

void Window::resize(int width, int height) {
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("expected positive window dimensions");
    glfwSetWindowSize(liveWindow(*this), width, height);
}

void Window::minimize() { glfwIconifyWindow(liveWindow(*this)); }
void Window::restore() { glfwRestoreWindow(liveWindow(*this)); }

#ifndef __APPLE__
bool Window::setIcon(const std::optional<std::filesystem::path>& path) {
    auto* native = dynamic_cast<VulkanWindow&>(*this).glfwWindow();
    std::optional<ImageReader> image;
    GLFWimage icon{};
    if (path) {
        std::ifstream file(*path, std::ios::binary);
        if (!file)
            throw std::runtime_error("failed to open icon file");
        image.emplace(file);
        icon = {image->width, image->height,
                reinterpret_cast<unsigned char*>(const_cast<char*>(image->pixels))};
    }

    glfwGetError(nullptr);
    glfwSetWindowIcon(native, path ? 1 : 0, path ? &icon : nullptr);
    const char* message = nullptr;
    const int error = glfwGetError(&message);
    if (error == GLFW_FEATURE_UNAVAILABLE)
        return false;
    if (error != GLFW_NO_ERROR)
        throw std::runtime_error(message);
    return true;
}
#endif

std::vector<WindowDisplay> windowDisplays(Window& window) {
    auto* native = dynamic_cast<VulkanWindow&>(window).glfwWindow();
    auto* current = glfwGetWindowMonitor(native);
    const bool locate = !current && glfwGetPlatform() != GLFW_PLATFORM_WAYLAND;
    int x{}, y{}, width{}, height{};
    if (locate) {
        glfwGetWindowPos(native, &x, &y);
        glfwGetWindowSize(native, &width, &height);
    }
    int count{};
    auto monitors = glfwGetMonitors(&count);
    std::vector<WindowDisplay> result;
    int64_t bestArea = 0;
    for (int i = 0; i < count; ++i) {
        auto* monitor = monitors[i];
        const auto* mode = glfwGetVideoMode(monitor);
        if (!mode) continue;
        if (locate) {
            int mx, my;
            glfwGetMonitorPos(monitor, &mx, &my);
            const int w = std::max(0, std::min(x + width, mx + mode->width) - std::max(x, mx));
            const int h = std::max(0, std::min(y + height, my + mode->height) - std::max(y, my));
            const auto area = int64_t(w) * h;
            if (area > bestArea) {
                current = monitor;
                bestArea = area;
            }
        }
        const char* name = glfwGetMonitorName(monitor);
        result.push_back({reinterpret_cast<std::uintptr_t>(monitor), name ? name : "Monitor",
                          {mode->width, mode->height}, false});
    }
    for (auto& display : result)
        display.current = display.id == reinterpret_cast<std::uintptr_t>(current);
    return result;
}

bool moveToDisplay(Window& window, std::uintptr_t id) {
    auto& vkWindow = dynamic_cast<VulkanWindow&>(window);
    auto* native = vkWindow.glfwWindow();
    int count{};
    auto monitors = glfwGetMonitors(&count);
    for (int i = 0; i < count; ++i) {
        auto* target = monitors[i];
        if (reinterpret_cast<std::uintptr_t>(target) != id) continue;
        auto* current = glfwGetWindowMonitor(native);
        if (current == target) return true;
        glfwGetError(nullptr);
        const bool wayland = glfwGetPlatform() == GLFW_PLATFORM_WAYLAND;
        if (vkWindow.isFullscreen() || wayland) {
            const auto* mode = glfwGetVideoMode(target);
            if (!mode) return false;
            int x = 0, y = 0;
            if (!wayland) glfwGetMonitorPos(target, &x, &y);
            glfwSetWindowMonitor(native, wayland ? target : nullptr, x, y, mode->width, mode->height, GLFW_DONT_CARE);
        } else {
            int x, y, width, height, windowWidth, windowHeight;
            glfwGetMonitorWorkarea(target, &x, &y, &width, &height);
            glfwGetWindowSize(native, &windowWidth, &windowHeight);
            glfwSetWindowPos(native, x + std::max(0, (width - windowWidth) / 2),
                                     y + std::max(0, (height - windowHeight) / 2));
        }
        return glfwGetError(nullptr) == GLFW_NO_ERROR;
    }
    return false;
}

std::unique_ptr<Window> Window::create(WindowCreateFlags flags, std::string_view title, int width, int height) {
    return create(flags, title, width, height, {});
}

std::unique_ptr<Window> Window::create(WindowCreateFlags flags, std::string_view title, int width, int height,
                                      std::string_view adapter) {
    return create(flags, title, width, height, adapter, {});
}

std::unique_ptr<Window> Window::create(WindowCreateFlags flags, std::string_view title, int width, int height,
                                      std::string_view adapter, std::string_view appId) {
    return std::make_unique<VulkanWindow>(std::string(title).c_str(), width, height, flags, adapter, appId);
}
}  // namespace hotfish
