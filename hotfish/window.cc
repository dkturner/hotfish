// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"
#include <cstring>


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
        auto pb = _newPipelineBuilder(requireWindow(), this);
        attach(pb);
        return std::unique_ptr<hotfish::PipelineBuilder>(pb);
    }

    hotfish::ComputePipeline* addComputePipeline(const hotfish::Shader& shader,
            uint32_t bindingCount, uint32_t pushConstantBytes) override {
        ensureValidState();
        return own(_newComputePipeline(*device, shader, bindingCount, pushConstantBytes));
    }

    std::unique_ptr<hotfish::DescriptorSetBuilder> addDescriptorSet() override {
        ensureValidState();
        auto db = _newDescriptorSetBuilder(requireWindow(), this, this);
        attach(db);
        return std::unique_ptr<hotfish::DescriptorSetBuilder>(db);
    }

    hotfish::RenderPass* addRenderPass(int multisampleLevel) override {
        ensureValidState();
        return own(std::unique_ptr<IRenderPass>(_newRenderPass(requireWindow(), multisampleLevel)));
    }

    hotfish::RenderPass* addRenderPass(hotfish::Image* target) override {
        ensureValidState();
        auto* image = dynamic_cast<IVulkanImage*>(target);
        if (!image || !image->renderTarget || image->activeGroup()->device != device)
            throw std::invalid_argument("render pass requires an allocated target image from this window");
        return own(std::unique_ptr<IRenderPass>(_newRenderPass(requireWindow(), 0, image)));
    }

    hotfish::Buffer* allocateBuffer(size_t size, hotfish::BufferUsage usage) override {
        ensureValidState();
        return own(std::unique_ptr<IBuffer>(_newBuffer(device, this, size, usage)));
    }

    hotfish::Image* allocateImage(uint32_t width, uint32_t height, hotfish::ImageFormat format, bool cubemap) override {
        ensureValidState();
        return own(std::unique_ptr<IVulkanImage>(_allocateImage(requireWindow(), width, height, format, cubemap)));
    }

    hotfish::Image* loadImage(std::istream& stream) override {
        ensureValidState();
        ImageReader image(stream);
        return own(std::unique_ptr<IVulkanImage>(_newImage(device, this, &image)));
    }

    hotfish::Image* loadImage(const char* data, size_t size) override {
        ensureValidState();
        ImageReader image(data, size);
        return own(std::unique_ptr<IVulkanImage>(_newImage(device, this, &image)));
    }

    hotfish::Image* loadImage(const hotfish::ImageDescriptor& descriptor, const char* data) override {
        ensureValidState();
        return own(std::unique_ptr<IVulkanImage>(_newImage(device, this, &descriptor, data)));
    }

    hotfish::Semaphore* createSemaphore(uint64_t initialValue) override {
        ensureValidState();
        return own(std::unique_ptr<ISemaphore>(_newSemaphore(device, this, initialValue)));
    }

   private:
    IVulkanWindow* window() override { return dynamic_cast<IVulkanWindow*>(device); }

    IVulkanWindow* requireWindow() {
        auto* owner = window();
        if (!owner)
            throw std::logic_error("graphics pipeline resources require a window");
        return owner;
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

class HostAllocator {
   public:
    HostAllocator() {
        callbacks = {
            .pUserData = this,
            .pfnAllocation = &HostAllocator::malloc,
            .pfnReallocation = &HostAllocator::realloc,
            .pfnFree = &HostAllocator::free
        };
    }
    ~HostAllocator() {
        for (auto it : chunks)
            std::free(it.first);
    }
    operator VkAllocationCallbacks*() { return &callbacks; }

   private:
    VkAllocationCallbacks callbacks;
    std::map<void*, size_t> chunks;

    static void* malloc(void* userData, size_t size, size_t alignment,
                        VkSystemAllocationScope scope) {
        HostAllocator* self = static_cast<HostAllocator*>(userData);
        void* p = std::malloc(size);
        self->chunks[p] = size;
        return p;
    }
    static void* realloc(void* userData, void* original, size_t size, size_t alignment, VkSystemAllocationScope scope) {
        HostAllocator* self = static_cast<HostAllocator*>(userData);
        void* p = std::malloc(size);
        auto it = self->chunks.find(original);
        std::memcpy(p, original, it->second);
        self->chunks[p] = size;
        self->chunks.erase(it);
        return p;
    }
    static void free(void* userData, void* hostData) {
        HostAllocator* self = static_cast<HostAllocator*>(userData);
        auto it = self->chunks.find(hostData);
        std::free(hostData);
        self->chunks.erase(it);
    }
};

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

    createInfo.enabledExtensionCount = extensions.size();
    createInfo.ppEnabledExtensionNames = extensions.data();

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

class VulkanWindow : public BaseResourceGroup<IVulkanWindow> {
public:
    VulkanWindow(const char* title, int desiredWidth, int desiredHeight, hotfish::WindowCreateFlags flags) :
        BaseResourceGroup(this) {
        ltrace();
        try {
            initVulkan(title, desiredWidth, desiredHeight, flags);
            pickPhysicalDevice(flags);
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
            vkDeviceWaitIdle(vkDevice);
            static_cast<IResourceOwner*>(this)->dispose();
        }
        for (auto dc : dcPool) delete dc;
    }

    bool shouldClose() override {
        return disposed() || glfwWindowShouldClose(window);
    }

    void pollEvents() override {
        dscroll.x = scroll.x;
        dscroll.y = scroll.y;
        scroll = {};
        glfwPollEvents();
        inputFrame.clear();
        inputPending.swap(inputFrame);
        pointerFrame.clear();
        for (const auto& event : inputFrame)
            if (const auto* pointer = std::get_if<hotfish::PointerEvent>(&event.data))
                pointerFrame.push_back(*pointer);
        for (auto dc : dcPool)
            dc->collectCompleted();
    }

    void close() override {
        if (disposed())
            return;
        vkDeviceWaitIdle(vkDevice);
        static_cast<IResourceOwner*>(this)->dispose();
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
        glfwSetInputMode(window, GLFW_CURSOR, mode);
        return oldMode;
    }

    hotfish::WindowCoordinate mousePosition() override {
        hotfish::WindowCoordinate result {};
        glfwGetCursorPos(window, &result.x, &result.y);
        return result;
    }
    
    hotfish::MouseButtonState mouseButtons() override {
        hotfish::MouseButtonState state {};
        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS)   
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
    VkPhysicalDevice vkPhysicalDevice() override { return physicalDevice; }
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

    virtual hotfish::Size2D windowSize() override {
        hotfish::Size2D size;
        glfwGetWindowSize(window, &size.width, &size.height);
        return size;
    }

    virtual void waitIdle() override {
        ensureValidState();
        vkDeviceWaitIdle(vkDevice);
        for (auto dc : dcPool)
            dc->collectCompleted();
    }

    void dispatch(const hotfish::ComputeDispatch& command) override {
        dispatchBatch({&command, 1});
    }

    void dispatchBatch(std::span<const hotfish::ComputeDispatch> commands) override {
        ensureValidState();
        _submitCompute(*this, commands);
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

    void invalidateSwapchain() override {
        swapchainInvalid = true;
    }

    void presentationCompleted(int generation) override {
        // Reacquiring and waiting on a previously presented image proves that
        // this generation has finished a present and replaced the retired ones.
        std::erase_if(retiredSwapchains, [generation](const auto& retired) {
            return retired->id < generation;
        });
    }

    AllocationManager* allocMgr() override {
        return allocator.get();
    }

protected:
    void dispose(bool disposing) override {
        ltrace();
        for (auto dc : dcPool)
            if (dc)
                dc->dispose();
        closeResources();
        retiredSwapchains.clear();
        currentSwapchain.reset();
        allocator.reset();
        if (vkDevice) {
            vkDestroyCommandPool(vkDevice, gfxCmdPool, nullptr);
            vkDestroyDevice(vkDevice, nullptr);
        }
        if (vulkan) {
            vkDestroySurfaceKHR(vulkan, surface, nullptr);
            vkDestroyInstance(vulkan, nullptr);
        }
        if (window)
            glfwDestroyWindow(window);
        if (glfwInitialized)
            glfwTerminate();
    }

private:
    const std::vector<const char*> deviceExtensions = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,
        VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME,
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
        VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
        VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
        "VK_KHR_fragment_shader_barycentric",
#ifdef BUILD_CUDA_SUPPORT
#ifdef _WIN64
        VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME,
#else
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
#endif
#endif
    };

    GLFWwindow* window = nullptr;
    VkInstance vulkan = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties deviceProperties;
    VkPhysicalDeviceFeatures2 deviceFeatures;
    VkPhysicalDeviceDescriptorIndexingFeatures indexingFeatures;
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
    bool swapchainInvalid = true;
    hotfish::Size2D swapchainFramebufferSize {};
    ICudaDevice* cudaSupport = nullptr;
    bool firstShow = true;
    bool glfwInitialized = false;
    hotfish::WindowCoordinate scroll, dscroll;
    std::vector<hotfish::PointerEvent> pointerFrame;
    std::vector<hotfish::WindowInputEvent> inputPending, inputFrame;
    std::uint64_t inputSequence = 0;

    void initVulkan(const char* title, int desiredWidth, int desiredHeight,
                    hotfish::WindowCreateFlags flags) {
        if (!glfwInit())
            throw std::runtime_error("failed to initialize GLFW");
        glfwInitialized = true;
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        int width = desiredWidth;
        int height = desiredHeight;
        GLFWmonitor* monitor = glfwGetPrimaryMonitor();
        if (flags & hotfish::fullscreenWindow) {
            if (!monitor)
                throw std::runtime_error("no monitor available for fullscreen");
            auto mode = glfwGetVideoMode(monitor);
            if (!mode)
                throw std::runtime_error("failed to query fullscreen video mode");
            glfwWindowHint(GLFW_RED_BITS, mode->redBits);
            glfwWindowHint(GLFW_GREEN_BITS, mode->greenBits);
            glfwWindowHint(GLFW_BLUE_BITS, mode->blueBits);
            glfwWindowHint(GLFW_REFRESH_RATE, mode->refreshRate);
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
            width = mode->width;
            height = mode->height;
        }
        if (monitor && (flags & hotfish::unscaledDPI) == 0) {
            float xscale, yscale;
            glfwGetMonitorContentScale(monitor, &xscale, &yscale);
            width = (int)(width * xscale);
            height = (int)(height * yscale);
        }
        this->window = glfwCreateWindow(width, height, title, nullptr, nullptr);
        if (!this->window)
            throw std::runtime_error("failed to create GLFW window");
        if (flags & hotfish::fullscreenWindow) {
            int xpos, ypos;
            glfwGetMonitorPos(monitor, &xpos, &ypos);
            glfwSetWindowPos(this->window, xpos, ypos);
        }
        glfwSetWindowUserPointer(this->window, this);
        glfwSetScrollCallback(this->window, scrollCallback);
        glfwSetKeyCallback(this->window, keyCallback);
        glfwSetCharCallback(this->window, charCallback);
        glfwSetMouseButtonCallback(this->window, mouseButtonCallback);
        glfwSetWindowFocusCallback(this->window, focusCallback);
        scroll = dscroll = {};

        uint32_t extensionCount = 0;
        auto extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
        vulkan = createInstance(title, (flags & hotfish::validationEnabled) != 0,
                                {extensions, extensionCount});
        if (glfwCreateWindowSurface(this->vulkan, this->window, nullptr, &this->surface) != VK_SUCCESS)
            throw std::runtime_error("failed to create window surface");
    }

    void pickPhysicalDevice(hotfish::WindowCreateFlags flags) {
        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(vulkan, &deviceCount, nullptr);
        if (deviceCount == 0)
            throw std::runtime_error("failed to find GPUs with Vulkan support!");
        std::vector<VkPhysicalDevice> devices(deviceCount);
        vkEnumeratePhysicalDevices(vulkan, &deviceCount, devices.data());
        QueueFamilyIndices indices;
        for (const auto& device : devices) {
            if (!isDeviceSuitable(device))
                continue;
            indices = findQueueFamilies(device);
            if (!indices.isComplete())
                continue;
            this->physicalDevice = device;
            break;
        }
        if (this->physicalDevice == VK_NULL_HANDLE)
            throw std::runtime_error("no suitable devices found");

        this->queueIndices = indices;
        std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
        std::set<uint32_t> uniqueQueueFamilies = {indices.graphicsFamily.value(), indices.presentFamily.value()};
        float queuePriority = 1.0f;
        for (uint32_t queueFamily : uniqueQueueFamilies) {
            VkDeviceQueueCreateInfo queueCreateInfo{};
            queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queueCreateInfo.queueFamilyIndex = queueFamily;
            queueCreateInfo.queueCount = 1;
            queueCreateInfo.pQueuePriorities = &queuePriority;
            queueCreateInfos.push_back(queueCreateInfo);
        }

        vkGetPhysicalDeviceProperties(physicalDevice, &deviceProperties);
        fetchDeviceUUID();

        HostAllocator hostMem;
        deviceFeatures.pNext = nullptr;
        VkPhysicalDeviceShaderFloat16Int8Features enabledShaderf16i8 {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            .shaderFloat16 = VK_TRUE,
            .shaderInt8 = VK_TRUE,
        };
        // VkPhysicalDeviceVulkan11Features enabledVulkan11{
        //     .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        //     .pNext = &enabledShaderf16i8,
        //     .uniformAndStorageBuffer16BitAccess = VK_TRUE,
        // };
        VkPhysicalDevice16BitStorageFeatures enabled16BitStorage{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            .pNext = &enabledShaderf16i8,
            .uniformAndStorageBuffer16BitAccess = VK_TRUE,
        };
        VkPhysicalDeviceTimelineSemaphoreFeatures enabledTimelineSemaphore {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            .pNext = &enabled16BitStorage,
            .timelineSemaphore = VK_TRUE
        };
        VkPhysicalDeviceRobustness2FeaturesEXT enabledRobustness {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
            .pNext = &enabledTimelineSemaphore,
            .nullDescriptor = VK_TRUE
        };
        VkPhysicalDeviceDescriptorIndexingFeatures enabledIndexing {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
            .pNext = &enabledRobustness,
            .descriptorBindingPartiallyBound = VK_TRUE,
            .runtimeDescriptorArray = VK_TRUE,
        };
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR enabledBarycentrics{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
            .pNext = &enabledIndexing,
            .fragmentShaderBarycentric = VK_TRUE,
        };
        VkPhysicalDeviceFeatures2 enabledFeatures {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &enabledBarycentrics,
            .features = {
                .samplerAnisotropy = VK_TRUE,
                .shaderInt16 = VK_TRUE,
            },
        };
        VkDeviceCreateInfo createInfo {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &enabledFeatures,
            .queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size()),
            .pQueueCreateInfos = queueCreateInfos.data(),
            .enabledLayerCount = 0,
            .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
            .ppEnabledExtensionNames = deviceExtensions.data(),
        };
        if (vkCreateDevice(physicalDevice, &createInfo, nullptr, &this->vkDevice) != VK_SUCCESS)
            throw std::runtime_error("failed to create logical device");

        depthFormat = chooseDepthFormat();

        vkGetDeviceQueue(this->vkDevice, indices.graphicsFamily.value(), 0, &this->graphicsQueue);
        vkGetDeviceQueue(this->vkDevice, indices.presentFamily.value(), 0, &this->presentQueue);

        this->swapchainSupport = querySwapchainSupport(physicalDevice);
        recreateSwapchain();

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = indices.graphicsFamily.value();
        if (vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &this->gfxCmdPool) != VK_SUCCESS)
            throw std::runtime_error("failed to create command pool");

        int frameCount = std::max(
            std::min(swapchainSupport.capabilities.maxImageCount, uint32_t(3)),
            swapchainSupport.capabilities.minImageCount);
        dcPool.resize(frameCount);
        for (int i = 0; i < frameCount; ++ i) {
            dcPool[i] = _newDrawContext(this, gfxCmdPool);
            dcPool[i]->slotIndex = i;
        }
        dcIndex = 0;
    }

    void fetchDeviceUUID() {
        VkPhysicalDeviceIDProperties vkPhysicalDeviceIDProperties = {};
        vkPhysicalDeviceIDProperties.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        vkPhysicalDeviceIDProperties.pNext = NULL;

        VkPhysicalDeviceProperties2 vkPhysicalDeviceProperties2 = {};
        vkPhysicalDeviceProperties2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        vkPhysicalDeviceProperties2.pNext = &vkPhysicalDeviceIDProperties;

        PFN_vkGetPhysicalDeviceProperties2 fpGetPhysicalDeviceProperties2;
        fpGetPhysicalDeviceProperties2 =
            (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(
                vulkan, "vkGetPhysicalDeviceProperties2");
        if (fpGetPhysicalDeviceProperties2 != nullptr) {
            fpGetPhysicalDeviceProperties2(physicalDevice,
                                           &vkPhysicalDeviceProperties2);

            memcpy(deviceUUID, vkPhysicalDeviceIDProperties.deviceUUID,
                   VK_UUID_SIZE);
        } else {
            memset(deviceUUID, 0, VK_UUID_SIZE);
        }
    }

    bool isDeviceSuitable(VkPhysicalDevice device) {
        VkPhysicalDeviceProperties deviceProperties;
        vkGetPhysicalDeviceProperties(device, &deviceProperties);
        if (deviceProperties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            return false;
        VkPhysicalDeviceRobustness2FeaturesEXT robustnessFeatures {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
        };
        indexingFeatures = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
            .pNext = &robustnessFeatures,
        };
        deviceFeatures = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &indexingFeatures,
        };
        vkGetPhysicalDeviceFeatures2(device, &deviceFeatures);
        if (!deviceFeatures.features.geometryShader)
            return false;
        if (!deviceFeatures.features.samplerAnisotropy)
            return false;
        if (!indexingFeatures.descriptorBindingPartiallyBound)
            return false;
        if (!indexingFeatures.runtimeDescriptorArray)
            return false;
        if (!robustnessFeatures.nullDescriptor)
            return false;
        uint32_t extensionCount;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> availableExtensions(extensionCount);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, availableExtensions.data());

        std::set<std::string> requiredExtensions(deviceExtensions.begin(), deviceExtensions.end());

        for (const auto& extension : availableExtensions) {
            requiredExtensions.erase(extension.extensionName);
        }
        if (!requiredExtensions.empty())
            return false;

        SwapchainSupportDetails swapchainSupport = querySwapchainSupport(device);
        if (swapchainSupport.formats.empty()  || swapchainSupport.presentModes.empty())
            return false;       
        return true;
    }

    SwapchainSupportDetails querySwapchainSupport(VkPhysicalDevice device) {
        SwapchainSupportDetails details;
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &details.capabilities);
        uint32_t formatCount;
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, nullptr);
        if (formatCount != 0) {
            details.formats.resize(formatCount);
            vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, details.formats.data());
        }
        uint32_t presentModeCount;
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, nullptr);
        if (presentModeCount != 0) {
            details.presentModes.resize(presentModeCount);
            vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, details.presentModes.data());
        }
        return details;
    }

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device) {
        QueueFamilyIndices indices;

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);

        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());    
        int i = 0;
        for (const auto& queueFamily : queueFamilies) {
            const bool compute = queueFamily.queueFlags & VK_QUEUE_COMPUTE_BIT;
            if ((queueFamily.queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                (compute || !indices.graphicsSupportsCompute)) {
                indices.graphicsFamily = i;
                indices.graphicsSupportsCompute = compute;
            }
            VkBool32 presentSupport = false;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, i, this->surface, &presentSupport);
            if (presentSupport)
                indices.presentFamily = i;
            i++;
        }
        return indices;
    }

    VkFormat chooseDepthFormat() {
        VkFormat candidates[] = {
            VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_D32_SFLOAT_S8_UINT,
            VK_FORMAT_D24_UNORM_S8_UINT
        };
        for (auto format : candidates) {
            VkFormatProperties props;
            vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &props);
            if ((props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0)
                return format;
        }
        return VK_FORMAT_UNDEFINED;
    }

    void ensureValidSwapchain() {
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        if (swapchainInvalid || !currentSwapchain ||
            swapchainFramebufferSize != hotfish::Size2D{width, height})
            recreateSwapchain();
    }

    void recreateSwapchain() {
        ltrace();
        if (std::any_of(dcPool.begin(), dcPool.end(), [](auto dc) { return dc && dc->isRecording(); }))
            throw std::logic_error("finish recording active frames before recreating the swapchain");
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        while (width == 0 || height == 0) {
            if (glfwWindowShouldClose(window))
                throw std::runtime_error("window closed while waiting for a drawable framebuffer");
            glfwWaitEvents();
            glfwGetFramebufferSize(window, &width, &height);
        }
        swapchainSupport = querySwapchainSupport(physicalDevice);
        guard_config("waiting for the device before recreating the swapchain", vkDeviceWaitIdle(vkDevice));
        for (auto dc : dcPool)
            dc->collectCompleted();
        auto* oldSwapchain = currentSwapchain.get();
        if (currentSwapchain)
            retiredSwapchains.emplace_back(std::move(currentSwapchain));
        currentSwapchain.reset(_newSwapchain(this, width, height, oldSwapchain));
        swapchainFramebufferSize = {width, height};
        swapchainInvalid = false;
    }

    void createAllocator() {
        allocator = std::unique_ptr<AllocationManager>(new AllocationManager(
            vulkan, vkDevice, physicalDevice, graphicsQueue, gfxCmdPool));
    }

    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
        auto me = reinterpret_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        me->scroll.x += xoffset;
        me->scroll.y += yoffset;
    }

    void queueInput(hotfish::WindowInputEvent::Data event) {
        inputPending.push_back({++inputSequence, event});
    }

    static void keyCallback(GLFWwindow* window, int key, int, int action, int mods) {
        if (action != GLFW_PRESS && action != GLFW_REPEAT)
            return;
        const bool shortcut = (mods & (GLFW_MOD_CONTROL | GLFW_MOD_SUPER)) && !(mods & GLFW_MOD_ALT);
        if (!shortcut && (key == GLFW_KEY_A || key == GLFW_KEY_C || key == GLFW_KEY_V || key == GLFW_KEY_X))
            return;
        using Key = hotfish::EditKeyEvent::Key;
        Key editKey;
        switch (key) {
        case GLFW_KEY_LEFT: editKey = Key::left; break;
        case GLFW_KEY_RIGHT: editKey = Key::right; break;
        case GLFW_KEY_HOME: editKey = Key::home; break;
        case GLFW_KEY_END: editKey = Key::end; break;
        case GLFW_KEY_BACKSPACE: editKey = Key::backspace; break;
        case GLFW_KEY_DELETE: editKey = Key::deleteForward; break;
        case GLFW_KEY_TAB: editKey = Key::tab; break;
        case GLFW_KEY_ENTER:
        case GLFW_KEY_KP_ENTER: editKey = Key::enter; break;
        case GLFW_KEY_ESCAPE: editKey = Key::escape; break;
        case GLFW_KEY_A: editKey = Key::a; break;
        case GLFW_KEY_C: editKey = Key::c; break;
        case GLFW_KEY_V: editKey = Key::v; break;
        case GLFW_KEY_X: editKey = Key::x; break;
        default: return;
        }
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        self->queueInput(hotfish::EditKeyEvent{editKey, hotfish::KeyboardModifierState(mods)});
    }

    static void charCallback(GLFWwindow* window, unsigned int codepoint) {
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        self->queueInput(static_cast<char32_t>(codepoint));
    }

    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int) {
        if (button != GLFW_MOUSE_BUTTON_LEFT)
            return;
        auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
        using Type = hotfish::PointerEvent::Type;
        self->queueInput(hotfish::PointerEvent{
            action == GLFW_PRESS ? Type::press : Type::release, self->mousePosition()});
    }

    static void focusCallback(GLFWwindow* window, int focused) {
        if (!focused) {
            auto* self = static_cast<VulkanWindow*>(glfwGetWindowUserPointer(window));
            self->queueInput(hotfish::PointerEvent{hotfish::PointerEvent::Type::cancel, {}});
        }
    }
};

class HeadlessDevice final : public BaseResourceGroup<hotfish::Device>, public IVulkanDevice {
public:
    explicit HeadlessDevice(bool validation) : BaseResourceGroup(this) {
        try {
            instance = createInstance("Hotfish compute", validation);
            uint32_t count = 0;
            guard_config("enumerating Vulkan devices", vkEnumeratePhysicalDevices(instance, &count, nullptr));
            std::vector<VkPhysicalDevice> devices(count);
            guard_config("enumerating Vulkan devices", vkEnumeratePhysicalDevices(instance, &count, devices.data()));
            for (auto physical : devices) {
                if (initialize(physical))
                    return;
            }
            throw hotfish::feature_not_available("no Vulkan compute device found", VK_ERROR_FEATURE_NOT_PRESENT);
        } catch (...) {
            IResourceOwner::dispose();
            throw;
        }
    }

    ~HeadlessDevice() override {
        vkDeviceWaitIdle(vkDevice);
        IResourceOwner::dispose();
    }

    const hotfish::ResourceGroup* parent() const override { return nullptr; }
    AllocationManager* allocMgr() override { return allocator.get(); }
    VkPhysicalDeviceProperties* vkDeviceProperties() override { return &properties; }
    VkQueue vkGraphicsQueue() override { return queue; }
    VkCommandPool vkCommandPool() override { return pool; }
    VkPhysicalDevice vkPhysicalDevice() override { return physicalDevice; }
    uint32_t vkGraphicsQueueFamily() const override { return queueFamily; }

    void dispatch(const hotfish::ComputeDispatch& command) override {
        dispatchBatch({&command, 1});
    }

    void dispatchBatch(std::span<const hotfish::ComputeDispatch> commands) override {
        ensureValidState();
        _submitCompute(*this, commands);
    }

    void waitIdle() override {
        guard_config("waiting for the compute device", vkDeviceWaitIdle(vkDevice));
    }

private:
    VkInstance instance = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkPhysicalDeviceProperties properties{};
    std::unique_ptr<AllocationManager> allocator;

    bool initialize(VkPhysicalDevice physical) {
        vkGetPhysicalDeviceProperties(physical, &properties);
        if (properties.apiVersion < VK_API_VERSION_1_3)
            return false;
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        };
        VkPhysicalDeviceFeatures2 features{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &timeline,
        };
        vkGetPhysicalDeviceFeatures2(physical, &features);
        if (!timeline.timelineSemaphore)
            return false;

        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
        auto family = std::ranges::find_if(queues, [](const auto& candidate) {
            return candidate.queueFlags & VK_QUEUE_COMPUTE_BIT;
        });
        if (family == queues.end())
            return false;
        auto index = static_cast<uint32_t>(family - queues.begin());
        std::vector<const char*> extensions;
#if defined(BUILD_CUDA_SUPPORT) && defined(__linux__)
        uint32_t extensionCount = 0;
        guard_config("enumerating compute device extensions",
                     vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, nullptr));
        std::vector<VkExtensionProperties> available(extensionCount);
        guard_config("enumerating compute device extensions",
                     vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, available.data()));
        for (const auto* name : {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME})
            if (std::ranges::any_of(available, [&](const auto& ext) { return std::string_view(ext.extensionName) == name; }))
                extensions.push_back(name);
#endif
        const float priority = 1;
        VkDeviceQueueCreateInfo queueInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = index, .queueCount = 1, .pQueuePriorities = &priority,
        };
        VkDeviceCreateInfo deviceInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &timeline,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &queueInfo,
            .enabledExtensionCount = static_cast<uint32_t>(extensions.size()), .ppEnabledExtensionNames = extensions.data(),
        };
        guard_config("creating the compute device", vkCreateDevice(physical, &deviceInfo, nullptr, &vkDevice));
        physicalDevice = physical;
        queueFamily = index;
        vkGetDeviceQueue(vkDevice, index, 0, &queue);
        VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = index,
        };
        guard_config("creating the compute command pool", vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &pool));
        allocator = std::make_unique<AllocationManager>(instance, vkDevice, physical, queue, pool);
        return true;
    }

    void dispose(bool) override {
        closeResources();
        allocator.reset();
        if (vkDevice) {
            vkDestroyCommandPool(vkDevice, pool, nullptr);
            vkDestroyDevice(vkDevice, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
};

namespace hotfish {
std::unique_ptr<Device> Device::create(bool validation) {
    return std::make_unique<HeadlessDevice>(validation);
}

HOTFISH_PUBLIC std::unique_ptr<Window> Window::create(WindowCreateFlags flags, std::string_view title,
                                       int width, int height) {
    return std::unique_ptr<Window>(
        new VulkanWindow(title.data(), width, height, flags));
}
}  // namespace hotfish
