// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifdef HOTFISH_SAUCE

#include <atomic>
#include <set>
#include <optional>
#include <algorithm>
#include <functional>
#include <iostream>
#include <vector>
#include <list>
#include <memory>
#include <mutex>
#include <math.h>
#ifdef _WIN64
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#define GLFW_INCLUDE_VULKAN
// GLFW's Vulkan opt-in still includes OpenGL headers unless disabled.
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <hotfish/hotfish.hpp>
#include <vk_mem_alloc.h>
#include "buffer_access.hpp"

#if defined(NDEBUG) || !defined(HOTFISH_TRACE)
#define ftrace()
#define ltrace()
#define ldebug(text)
#else

#if defined(__GNUC__)
#define HOTFISH_FUNC_NAME __PRETTY_FUNCTION__
#elif defined(__FUNCSIG__)
#define HOTFISH_FUNC_NAME __FUNCSIG__
#elif defined(__FUNCTION__)
#define HOTFISH_FUNC_NAME __FUNCTION__
#elif defined(__cplusplus) && (__cplusplus >= 201103)
#define HOTFISH_FUNC_NAME __PRETTY_FUNCTION__
#else
#define HOTFISH_FUNC_NAME "undefined"
#endif

struct FunctionTracer {
    FunctionTracer(const char* name, const char* id);
    ~FunctionTracer();
    const char* m_name;
    const char* m_id;
};

const char* hf__trace_getid(void* obj);
void ldebug(const char* message);

#define ltrace() FunctionTracer hf__trace(HOTFISH_FUNC_NAME, hf__trace_getid(this))
#ifdef HOTFISH_TRACE_DRAW
#define ftrace() FunctionTracer hf__trace(HOTFISH_FUNC_NAME, hf__trace_getid(this))
#else
#define ftrace()
#endif

#endif

class HOTFISH_LOCAL ImageData {
public:
    int width;
    int height;
    int bytesPerPixel;
    int mipLevels;
    int arrayLayers;
    VkFormat format;
    const char* pixels;
    bool suppliedMips = false;
};

class HOTFISH_LOCAL ImageReader : public ImageData {
   public:
    ImageReader(std::istream& stream);
    ImageReader(const char* data, size_t size);
    ~ImageReader();
};

struct HOTFISH_LOCAL DisposalGuard {
    inline ~DisposalGuard() {
        for (auto d : disposers)
            d();
    }
    inline void reset() { disposers.resize(0); }
    inline void guard(std::function<void()> d) { disposers.push_back(d); }
    std::vector<std::function<void()>> disposers;
};

class IVulkanWindow;
class AllocationManager;
class UploadManager;
class UploadRecording;
class ResourceGroupStorage;
class ISwapchain;
class IDrawContext;
class PendingSubmission;

struct ComputeBatch {
    std::span<const hotfish::ComputeDispatch> commands;
    uint32_t repetitions = 1;
    // For a bound sequence, the first command with the same pipeline and ordered buffer regions.
    std::span<const size_t> descriptorSources{};
    // A bound sequence replaces this identity whenever its flattened commands change.
    std::shared_ptr<const std::byte> plan{};
};

class HOTFISH_LOCAL TransientDescriptorPools {
    struct Pool {
        Pool(VkDevice device, std::span<const VkDescriptorPoolSize> sizes);
        ~Pool();
        Pool(const Pool&) = delete;
        Pool& operator=(const Pool&) = delete;

        bool fits(std::span<const VkDescriptorPoolSize> sizes) const;
        VkDescriptorSet allocate(VkDescriptorSetLayout layout, std::span<const VkDescriptorPoolSize> sizes);
        bool reset() noexcept;

        VkDevice device;
        VkDescriptorPool handle = VK_NULL_HANDLE;
        uint32_t remainingSets;
        std::vector<VkDescriptorPoolSize> capacity;
        std::vector<VkDescriptorPoolSize> remaining;
    };

public:
    using Batch = std::list<Pool>;

    VkDescriptorSet allocate(VkDevice device, Batch& batch, VkDescriptorSetLayout layout,
                             std::span<const VkDescriptorPoolSize> sizes);
    void recycle(Batch& batch) noexcept;
    void clear() noexcept;

private:
    std::mutex mutex;
    Batch available;
};

class WindowCapture;
constexpr auto videoSource = hotfish::BufferUsageFlag(0x80000);
class HOTFISH_LOCAL IVulkanDevice {
public:
    virtual ~IVulkanDevice() = default;
    VkInstance videoInstance = VK_NULL_HANDLE;
    uint32_t videoFamily = VK_QUEUE_FAMILY_IGNORED;
    VkQueue videoQueue = VK_NULL_HANDLE;
    std::weak_ptr<WindowCapture> windowCapture;
    std::vector<std::weak_ptr<WindowCapture>> recorders;
    void closeRecorders() noexcept;
    VkDevice vkDevice = VK_NULL_HANDLE;
    // Queue operations (including presentation and device idle) require external synchronization.
    std::mutex queueMutex;
    VkQueue uploadQueue = VK_NULL_HANDLE;
    VkResult waitDeviceIdle() {
        std::lock_guard lock(queueMutex);
        return vkDeviceWaitIdle(vkDevice);
    }
    std::vector<std::shared_ptr<PendingSubmission>> pendingSubmissions;
    TransientDescriptorPools transientDescriptors;
    struct {
        bool rayQuery = false;
        bool multiDrawIndirect = false;
        bool drawIndirectCount = false;
        bool samplerAnisotropy = false;
        bool nullDescriptor = false;
        bool runtimeDescriptorArray = false;
        bool sampledImageArrayDynamicIndexing = false;
        bool fragmentShaderBarycentric = false;
        bool storageBuffer16BitAccess = false;
        bool storageBuffer8BitAccess = false;
        bool storageBufferFloat32AtomicAdd = false;
        bool externalMemory = false; ///< The platform's external memory extension is enabled.
        VkExternalSemaphoreHandleTypeFlags cudaSemaphoreHandles = 0;
    } features;
    virtual bool supportsCompute() const { return true; }
    virtual std::shared_ptr<hotfish::ComputeSubmission> submitComputeBatch(ComputeBatch batch) = 0;
    virtual bool supportsGraphics() const { return false; }
    virtual VkFormat preferredDepthFormat() { return VK_FORMAT_UNDEFINED; }
    hotfish::Device* publicDevice() { return dynamic_cast<hotfish::Device*>(this); }
    virtual VkQueue vkGraphicsQueue() = 0;
    virtual VkCommandPool vkCommandPool() = 0;
    virtual VkPhysicalDevice vkPhysicalDevice() const = 0;
    virtual uint32_t vkGraphicsQueueFamily() const = 0;
    virtual void requireNoActiveFrame() const {}
    virtual AllocationManager* allocMgr() const = 0;
    virtual VkPhysicalDeviceProperties* vkDeviceProperties() = 0;
};

class HOTFISH_LOCAL IResourceOwner : public std::enable_shared_from_this<IResourceOwner> {
   public:
    IResourceOwner()
    : parents(), children()
    {
        isDisposed = false;
    }
    
    virtual ~IResourceOwner();

    bool disposed() const {
        return this->isDisposed;
    }

    void dispose();
    void attach(IResourceOwner* child);
    void detach(IResourceOwner* child);
    std::shared_ptr<ResourceGroupStorage> activeGroup() const;
    void dependOn(std::shared_ptr<IResourceOwner> resource);
    void checkAccess() const {
        validateAccess();
        for (const auto& dependency : resourceDependencies)
            dependency->checkAccess();
    }
    const auto& dependencyGroups() const { return resourceGroups; }
    virtual void retire() {}

protected:
    virtual void dispose(bool disposing) = 0;
    virtual void validateAccess() const {}

private:
    friend class IResourceGroup;
    bool isDisposed;
    std::set<IResourceOwner*> parents;
    // Sibling groups may be created and destroyed concurrently. The parent
    // must outlive these operations, as for every borrowed resource handle.
    std::mutex childrenMutex;
    std::set<IResourceOwner*> children;
    std::weak_ptr<ResourceGroupStorage> group;
    std::vector<std::weak_ptr<ResourceGroupStorage>> resourceGroups;
    std::vector<std::shared_ptr<IResourceOwner>> resourceDependencies;
};

class HOTFISH_LOCAL ResourceGroupStorage {
public:
    explicit ResourceGroupStorage(IVulkanDevice* device) : device(device) {}

    IVulkanDevice* const device;
    bool closed = false;
    std::shared_ptr<UploadRecording> batch;
    uint64_t uploadValue = 0;
    bool graphicsUse = false;
    std::vector<std::shared_ptr<IResourceOwner>> resources;
};

class HOTFISH_LOCAL IResourceGroup {
   public:
    IVulkanDevice* const device;

    explicit IResourceGroup(IVulkanDevice* device)
        : device(device), storage(std::make_shared<ResourceGroupStorage>(device)) {}
    virtual ~IResourceGroup() = default;

    void closeResources();
    std::shared_ptr<ResourceGroupStorage> groupStorage() const {
        if (!storage || storage->closed)
            throw std::logic_error("resource group has been closed");
        return storage;
    }

    template<typename T>
    T* own(std::unique_ptr<T> object) {
        if (!storage || storage->closed)
            throw std::logic_error("resource group has been closed");
        auto resource = std::shared_ptr<T>(std::move(object));
        resource->group = storage;
        storage->resources.push_back(resource);
        return resource.get();
    }

private:
    std::shared_ptr<ResourceGroupStorage> storage;
};

class IVulkanPipeline;
class ISubpass;
class IVulkanImage;

namespace hotfish::scene { enum class SensorChannel; }

class HOTFISH_LOCAL IRenderPass : public hotfish::RenderPass,
                              public IResourceOwner {
   public:
    virtual void ensureFinalized(ISwapchain* swapchain) = 0;
    virtual void addPipeline(IVulkanPipeline* pipeline) = 0;
    virtual void removePipeline(IVulkanPipeline* pipeline) = 0;
    virtual VkRenderPass vkRenderPass() = 0;
    virtual IVulkanImage* targetImage() const = 0;
    // Sensor passes persist additional colour attachments after any MSAA resolve.
    std::vector<hotfish::scene::SensorChannel> sensorChannels;
    std::vector<IVulkanImage*> extraTargets;
    bool writes(IVulkanImage* image) const {
        return image == targetImage() || std::ranges::find(extraTargets, image) != extraTargets.end();
    }
    /// Replace a private offscreen target after a swapchain resize.
    virtual void retarget(IVulkanImage& image) = 0;
    virtual VkFramebuffer vkFramebuffer(ISwapchain* swapchain, int framebufferIndex) = 0;
    virtual VkImageView inputAttachmentView(
        ISwapchain* swapchain, int subpassIndex, hotfish::PipelineAttachmentType type,
        unsigned index, int framebufferIndex) = 0;
    virtual const std::vector<VkClearValue>& attachmentClearValues() const = 0;
    virtual VkSampleCountFlagBits multisampleBits() = 0;
};

class HOTFISH_LOCAL IVulkanPipeline : public hotfish::Pipeline,
                                  public IResourceOwner {
   public:
    IRenderPass* internalRenderPass;
    uint32_t subpassIndex;
    VkPrimitiveTopology topology;
    VkPipeline vkPipeline;
    VkPipelineLayout vkPipelineLayout;

    virtual void construct() = 0;
    virtual void invalidate() = 0;
    virtual size_t descriptorSetCount() const = 0;
};

class HOTFISH_LOCAL IVulkanPipelineBuilder : public hotfish::PipelineBuilder,
                                         public IResourceOwner {};

class HOTFISH_LOCAL IVulkanDescriptorSetBuilder : public hotfish::DescriptorSetBuilder,
                                                public IResourceOwner {};

struct HOTFISH_LOCAL DescriptorSetLayout {
    explicit DescriptorSetLayout(VkDevice device) : device(device) {}
    ~DescriptorSetLayout() { vkDestroyDescriptorSetLayout(device, handle, nullptr); }

    VkDevice device;
    VkDescriptorSetLayout handle = VK_NULL_HANDLE;
};

class HOTFISH_LOCAL IDescriptorSet : public hotfish::DescriptorSet,
                                 public IResourceOwner {
   public:
    std::shared_ptr<DescriptorSetLayout> layout;
    virtual VkDescriptorSet descriptorSet(IDrawContext& frame, IVulkanPipeline& pipeline) = 0;
    virtual const std::vector<uint32_t>& getDynamicOffsets(int slotIndex) = 0;
    virtual std::span<IVulkanImage* const> sampledTargets() const = 0;
    virtual void bufferReads(int slot, std::vector<BufferAccess>& reads) const = 0;
};

class HOTFISH_LOCAL ISubpass : public hotfish::Subpass {
   public:
    uint32_t subpassIndex;
    IRenderPass* internalRenderPass;
    bool outputShaderAttachments;
    bool readDepth = false;
    std::vector<VkFormat> extraColorFormats;
    uint32_t colorAttachmentCount() const;
};

class HOTFISH_LOCAL ISwapchain : public IResourceOwner {
public:
    int id;
    bool transferable = false;
    virtual VkFormat vkImageFormat() const = 0;
    virtual const VkExtent2D& vkExtent() const = 0;
    virtual size_t size() const = 0;
    virtual VkSwapchainKHR vkSwapchain() = 0;
    virtual VkImage vkImage(int imageIndex) = 0;
    virtual VkImageView vkImageView(int imageIndex) = 0;
    virtual VkSemaphore renderFinished(int imageIndex) = 0;
    virtual bool wasPresented(int imageIndex) const = 0;
    virtual void markPresented(int imageIndex) = 0;
};

class HOTFISH_LOCAL WindowCapture {
public:
    virtual void captureWindow(IDrawContext&, ISwapchain&) = 0;
    virtual void close() = 0;
    virtual ~WindowCapture() = default;
};

class HOTFISH_LOCAL IDrawContext : public hotfish::DrawContext,
                               public IResourceOwner {
   public:
    uint32_t imageIndex = 0;
    uint32_t slotIndex = 0;
    IRenderPass* currentPass = nullptr;
    IVulkanPipeline* currentPipeline = nullptr;
    virtual bool beginRecording(std::shared_ptr<ISwapchain> swapchain) = 0;
    virtual bool isRecording() const = 0;
    virtual void copyVideo(hotfish::Image* image, hotfish::Buffer& target, VkExtent2D size) = 0;
    virtual ISwapchain* swapchain() const = 0;
    virtual uint32_t framebufferIndex() const = 0;
    virtual void collectCompleted() = 0;
    virtual void retain(IResourceOwner& resource) = 0;
    /// Queue the whole compute batch only after every dispatch has been prepared.
    void dispatchBatch(std::span<const hotfish::ComputeDispatch> passes) { recordComputeBatch({passes}); }
    virtual void recordComputeBatch(ComputeBatch batch) = 0;
    /// Schedule a draw in the active instance of a subpass, highest priority first.
    /// The caller must retain the resources the callback will bind before scheduling it.
    virtual void deferDraw(hotfish::Subpass& subpass, float priority,
                           std::function<void(hotfish::DrawContext&)> draw) = 0;
    /// Record work in front of the active render pass after its draw list has been collected.
    virtual void beforePass(std::function<void(hotfish::DrawContext&)> prepare) = 0;
    /// Append dependent passes after the active render pass, before other work.
    virtual void afterPass(std::function<void(hotfish::DrawContext&)> finish) = 0;
    /// Publish temporal state only after the frame has been submitted.
    virtual void onSubmitted(std::function<void()> commit) = 0;
    /// Whether the render pass being recorded already has commands for this subpass.
    virtual bool subpassRecorded(hotfish::Subpass& subpass) = 0;
    virtual VkDescriptorSet attachmentDescriptors(
        IDescriptorSet* set, IVulkanPipeline& pipeline, std::span<const VkDescriptorPoolSize> sizes,
        const std::function<void(VkDescriptorSet)>& write) = 0;
};

class HOTFISH_LOCAL IBuffer : public hotfish::Buffer, public IResourceOwner {
   public:
    struct ExternalMemory { void* data; int cudaDevice; };
    VkBuffer vkBuffer;
    BufferAccessRanges submittedAccess;
    IBuffer(size_t size) : hotfish::Buffer(size) {}
    virtual VkDeviceMemory deviceMemory() = 0;
    virtual char* hostPointer() = 0;
    virtual hotfish::BufferUsage usage() const = 0;
    virtual ExternalMemory beginExternalAccess(std::optional<std::uintptr_t> cudaStream, size_t offset, size_t bytes) = 0;
    virtual void endExternalAccess() = 0;
};

class HOTFISH_LOCAL CudaSharedAllocation {
public:
    virtual ~CudaSharedAllocation() = default;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    virtual IBuffer::ExternalMemory acquire(std::optional<std::uintptr_t> cudaStream, size_t offset, size_t bytes) = 0;
    virtual void release() = 0;
    virtual bool externallyOwned() const noexcept = 0;
};

std::unique_ptr<CudaSharedAllocation> _allocateCudaSharedBuffer(IVulkanDevice&, const VkBufferCreateInfo&);
std::unique_ptr<IBuffer> _newImportedBuffer(IVulkanDevice&, size_t, hotfish::BufferUsage,
                                            std::unique_ptr<CudaSharedAllocation>);
int _cudaSharingDevice(const IVulkanDevice&, VkBufferUsageFlags);
void _recordBufferHandoff(IVulkanDevice&, VkCommandBuffer, VkBuffer, bool toExternal, bool cuda,
                          VkCommandBufferUsageFlags, size_t offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);
std::shared_ptr<hotfish::ComputeSubmission> _submitBufferHandoff(IVulkanDevice&, VkCommandBuffer, bool toExternal,
                                                                 VkSemaphore = VK_NULL_HANDLE);

inline VkBufferUsageFlags _vkBufferUsage(hotfish::BufferUsage usage) {
    auto flags = uint32_t(usage) & 0xffff;
    if (usage.writable())
        flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    return flags;
}

class HOTFISH_LOCAL IComputePipeline : public hotfish::ComputePipeline, public IResourceOwner {
public:
    explicit IComputePipeline(VkDevice device) : device(device) {}
    ~IComputePipeline() override;

    VkDevice device;
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t bindingCount = 0;
    uint32_t storageImageCount = 0;
    uint32_t pushConstantBytes = 0;
    std::string_view profileLabel = "compute";

protected:
    void dispose(bool disposing) override;
};

HOTFISH_LOCAL std::unique_ptr<IComputePipeline> _newComputePipeline(
    IVulkanDevice& device, const hotfish::Shader& shader, uint32_t bindingCount,
    uint32_t pushConstantBytes, uint32_t storageImageCount);
struct HOTFISH_LOCAL RecordedCompute {
    IComputePipeline* pipeline;
    VkDescriptorSet descriptors;
    std::array<uint32_t, 3> groups;
    std::vector<std::byte> pushConstants;
    std::vector<BufferAccess> accesses;
    VkBuffer indirect = VK_NULL_HANDLE;
    VkDeviceSize indirectOffset = 0;
    std::vector<std::pair<IVulkanImage*, VkAccessFlags>> images;

    void record(VkCommandBuffer command, ResourceAccessTracker& tracker) const;
};

struct HOTFISH_LOCAL RecordedComputeBatch {
    std::vector<RecordedCompute> commands;
    uint32_t repetitions;
    void record(VkCommandBuffer command, ResourceAccessTracker& tracker) const;
};

HOTFISH_LOCAL RecordedCompute _prepareCompute(
    IVulkanDevice& device, const hotfish::ComputeDispatch& command,
    TransientDescriptorPools::Batch& descriptors,
    const std::function<void(IResourceOwner&)>& retain, VkDescriptorSet descriptorsToReuse = VK_NULL_HANDLE);
HOTFISH_LOCAL RecordedComputeBatch _prepareComputeBatch(
    IVulkanDevice& device, ComputeBatch batch, TransientDescriptorPools::Batch& descriptors,
    const std::function<void(IResourceOwner&)>& retain);
HOTFISH_LOCAL std::shared_ptr<hotfish::ComputeSubmission> _submitCompute(
    IVulkanDevice& device, ComputeBatch batch);
// One query pool per profiled submission. Copy the timings before retiring the fence
// so a completion handle can outlive its frame slot and even the device.
struct HOTFISH_LOCAL FrameQueries {
    explicit FrameQueries(IVulkanDevice& device);
    ~FrameQueries();
    FrameQueries(const FrameQueries&) = delete;
    void begin(VkCommandBuffer command, size_t intervals);
    void mark(VkCommandBuffer command, std::string_view label);
    void collect() noexcept;

    VkDevice device;
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t bits;
    double millisecondsPerTick;
    std::chrono::steady_clock::time_point submitStart;
    hotfish::FrameProfile profile;
    std::vector<uint64_t> ticks;
    VkResult result = VK_SUCCESS;
};

HOTFISH_LOCAL std::shared_ptr<hotfish::ComputeSubmission> _submitFrame(
    IVulkanDevice& device, const VkSubmitInfo& submission, std::unique_ptr<FrameQueries> queries = {});
HOTFISH_LOCAL void _collectSubmissions(IVulkanDevice& device);
HOTFISH_LOCAL void _retireSubmissions(IVulkanDevice& device) noexcept;

class HOTFISH_LOCAL IVulkanImage : public hotfish::Image, public IResourceOwner {
   public:
    VkImage vkImage;
    bool renderTarget = false;
    bool uploadCancelled = false;
    void validateAccess() const override {
        if (uploadCancelled)
            throw std::logic_error("image upload was cancelled");
    }
    // Layer-major subresources. Uploaded, immutable images stay shader-readable.
    VkImageView storageView = VK_NULL_HANDLE;
    std::vector<ImageState> submittedLayouts;
    virtual VkFormat format() = 0;
    virtual VkImageViewType viewType() = 0;
    virtual uint32_t levelCount() = 0;
    virtual uint32_t layerCount() = 0;
};

struct HOTFISH_LOCAL QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;
    bool graphicsSupportsCompute = false;

    bool isComplete() {
        return graphicsFamily.has_value()
            && presentFamily.has_value();
    }
};

struct HOTFISH_LOCAL SwapchainSupportDetails {
    VkSurfaceCapabilitiesKHR capabilities;
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> presentModes;
};

class HOTFISH_LOCAL AllocationManager {
public:
    VmaAllocator allocator;
    AllocationManager(VkInstance instance, IVulkanDevice& device);
    ~AllocationManager();
    std::unique_ptr<UploadManager> uploads;
};

class HOTFISH_LOCAL IVulkanWindow : public hotfish::Window, public IVulkanDevice {
   public:
    bool supportsGraphics() const override { return true; }
    virtual uint8_t* vkDeviceUUID() = 0;
    virtual VkSurfaceKHR vkSurface() = 0;
    virtual const QueueFamilyIndices& vkQueueIndices() = 0;
    virtual const SwapchainSupportDetails& vkSwapchainSupport() = 0;
    virtual ISwapchain* swapchain() = 0;
    int frameSlotCount() override = 0;
    virtual void invalidateSwapchain(VkResult reason) = 0;
    virtual void presentationCompleted(int generation) = 0;
    virtual VkQueue vkPresentQueue() = 0;
    VkFormat preferredDepthFormat() override = 0;
};

class HOTFISH_LOCAL ICudaDevice : public hotfish::CudaDevice, public IResourceOwner {

};

class HOTFISH_LOCAL ISemaphore : public hotfish::Semaphore, public IResourceOwner {
   public:
    IVulkanDevice* window;
    VkSemaphore vkSemaphore;
};

HOTFISH_LOCAL std::string _formatExceptionMessage(const char* whileDoing, VkResult result);

inline void guard_config(const char* whileDoing, VkResult result) {
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
        auto msg = _formatExceptionMessage(whileDoing, result);
        switch (result) {
            case VK_ERROR_LAYER_NOT_PRESENT:
            case VK_ERROR_EXTENSION_NOT_PRESENT:
            case VK_ERROR_FEATURE_NOT_PRESENT:
            case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR:
            case VK_ERROR_INCOMPATIBLE_DRIVER:
            case VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT:
            case VK_ERROR_TOO_MANY_OBJECTS:
                throw hotfish::feature_not_available(msg.c_str(), result);
            default:
                throw hotfish::configuration_error(msg.c_str(), result);
        }
    }
}

HOTFISH_LOCAL ICudaDevice* _findCudaDevice(IVulkanWindow* window);
HOTFISH_LOCAL IVulkanPipelineBuilder* _newPipelineBuilder(
    IVulkanDevice* device, IResourceGroup* owner);
HOTFISH_LOCAL IVulkanDescriptorSetBuilder* _newDescriptorSetBuilder(
    IVulkanDevice* device, IResourceGroup* owner,
    hotfish::ResourceGroup* resourceGroup);
HOTFISH_LOCAL ISwapchain* _newSwapchain(IVulkanWindow* window, int width,
                                        int height,
                                        ISwapchain* retiredSwapchain);
HOTFISH_LOCAL VkSampleCountFlags _offscreenSampleCounts(IVulkanDevice& device, std::span<const VkFormat> colors);
HOTFISH_LOCAL IRenderPass* _newRenderPass(IVulkanDevice* device, int multisampleLevel, IVulkanImage* target = nullptr);
HOTFISH_LOCAL IDrawContext* _newDrawContext(IVulkanDevice* device,
                                            VkCommandPool gfxCmdPool);
HOTFISH_LOCAL IBuffer* _newBuffer(IVulkanDevice* device,
                                  IResourceGroup* resourceGroup, size_t size,
                                  hotfish::BufferUsage usage);
HOTFISH_LOCAL IVulkanImage* _newImage(IVulkanDevice* device,
                                      IResourceGroup* resourceGroup,
                                      const ImageData* image);
HOTFISH_LOCAL IVulkanImage* _newImage(IVulkanDevice* device,
                                      IResourceGroup* resourceGroup,
                                      const hotfish::ImageDescriptor* descriptor,
                                      const char* data);
HOTFISH_LOCAL IVulkanImage* _allocateImage(IVulkanDevice* device, uint32_t width, uint32_t height,
                                           hotfish::ImageFormat format, bool cubemap, bool storage);
HOTFISH_LOCAL ISemaphore* _newSemaphore(IVulkanDevice* device,
                                        IResourceGroup* resourceGroup,
                                        uint64_t initialValue);

HOTFISH_LOCAL std::string base64_encode(const unsigned char* src, size_t len);
HOTFISH_LOCAL std::string base64_decode(std::string_view data, const size_t len);
HOTFISH_LOCAL std::string decode_data_uri(std::string_view uri);

HOTFISH_LOCAL std::vector<char> repack(const char* src, size_t stride, size_t count,
                                       hotfish::DType srcType, size_t srcDim,
                                       hotfish::DType dstType, size_t dstDim);

#endif
