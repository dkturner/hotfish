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
#include <math.h>
#ifdef _WIN64
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <hotfish/hotfish.hpp>
#include <vk_mem_alloc.h>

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

class HOTFISH_LOCAL IResourceOwner {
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

protected:
    virtual void dispose(bool disposing) = 0;

private:
    bool isDisposed;
    std::set<IResourceOwner*> parents;
    std::set<IResourceOwner*> children;
};

class IVulkanWindow;

class HOTFISH_LOCAL IResourceGroup {
   public:
    IVulkanWindow* window;

    IResourceGroup(IVulkanWindow* window): window(window) {}
    virtual ~IResourceGroup() {
        for (auto deleter: deletables)
            deleter();
    }

    template<typename T>
    void deleteWithGroup(T* object) {
        deletables.push_back([object]() { delete object; });
    }

private:
    std::vector<std::function<void()>> deletables;
};

class IVulkanPipeline;
class ISubpass;

class HOTFISH_LOCAL IRenderPass : public hotfish::RenderPass,
                              public IResourceOwner {
   public:
    IResourceGroup* resourceGroup;
    virtual void ensureFinalized() = 0;
    virtual void addPipeline(IVulkanPipeline* pipeline) = 0;
    virtual VkRenderPass vkRenderPass() = 0;
    virtual VkFramebuffer vkFramebuffer(int imageIndex) = 0;
    virtual VkImageView swapchainInputAttachment(
        ISubpass* subpass, hotfish::PipelineAttachmentType type,
        int swapchainIndex) = 0;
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
    virtual void swapchainRecreated() = 0;
};

class HOTFISH_LOCAL IVulkanPipelineBuilder : public hotfish::PipelineBuilder,
                                         public IResourceOwner {};

class HOTFISH_LOCAL IDescriptorSet : public hotfish::DescriptorSet,
                                 public IResourceOwner {
   public:
    VkDescriptorPool vkDescriptorPool;
    VkDescriptorSetLayout vkDescriptorSetLayout;
    virtual VkDescriptorSet descriptorSet(int imageIndex) = 0;
    virtual const std::vector<uint32_t>& getDynamicOffsets(int swapchainIndex) = 0;
    virtual void swapchainRecreated() = 0;
    virtual void bindToPipeline(IVulkanPipeline* pipeline) = 0;
};

class HOTFISH_LOCAL ISubpass : public hotfish::Subpass {
   public:
    uint32_t subpassIndex;
    IRenderPass* internalRenderPass;
    // TODO: outputShaderAttachments will need to be an
    // array when we implement more complex cases like
    // G-Buffering.
    bool outputShaderAttachments;
};

class HOTFISH_LOCAL ISwapchain : public IResourceOwner {
public:
    int id;
    bool valid;
    virtual VkFormat vkImageFormat() const = 0;
    virtual const VkExtent2D& vkExtent() const = 0;
    virtual size_t size() const = 0;
    virtual VkSwapchainKHR vkSwapchain() = 0;
    virtual VkImageView vkImageView(int imageIndex) = 0;
};

class HOTFISH_LOCAL IDrawContext : public hotfish::DrawContext,
                               public IResourceOwner {
   public:
    uint32_t imageIndex;
    IRenderPass* currentPass;
    IVulkanPipeline* currentPipeline;
    virtual bool beginRecording() = 0;
};

class HOTFISH_LOCAL IBuffer : public hotfish::Buffer, public IResourceOwner {
   public:
    VkBuffer vkBuffer;
    IBuffer(size_t size) : hotfish::Buffer(size) {}
    virtual VkDeviceMemory deviceMemory() = 0;
    virtual char* hostPointer() = 0;
};

class HOTFISH_LOCAL IVulkanImage : public hotfish::Image, public IResourceOwner {
   public:
    VkImage vkImage;
    virtual VkFormat format() = 0;
    virtual VkImageViewType viewType() = 0;
    virtual uint32_t levelCount() = 0;
    virtual uint32_t layerCount() = 0;
};

struct HOTFISH_LOCAL QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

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
    AllocationManager(VkInstance instance, VkDevice device,
                      VkPhysicalDevice physicalDevice, VkQueue graphicsQueue,
                      VkCommandPool commandPool);
    ~AllocationManager();
    void stageData(VkBuffer target, size_t offset, const void* source, size_t size);
    size_t stageData(VkBuffer target, size_t offset, hotfish::DataStream* stream, size_t maxSize);
    void stageImage(VkImage target, const ImageData* source);
private:
    VkDevice device;
    VkQueue graphicsQueue;
    VkCommandPool commandPool;
    VkBuffer transferBuffer;
    VmaAllocation transferAllocation;
    void* transferData;
    size_t transferBufferSize;

    VkCommandBuffer beginOnceCommands();
    void endOnceCommands(VkCommandBuffer commandBuffer);
    void ensureStagingCapacity(size_t size);
    void transitionImageLayout(VkImage image, uint32_t mipLevels, uint32_t arrayLayers, VkImageLayout oldLayout, VkImageLayout newLayout);
};

class HOTFISH_LOCAL IVulkanWindow : public hotfish::Window {
   public:
    VkDevice vkDevice = VK_NULL_HANDLE;

    virtual uint8_t* vkDeviceUUID() = 0;
    virtual VkPhysicalDevice vkPhysicalDevice() = 0;
    virtual VkSurfaceKHR vkSurface() = 0;
    virtual const QueueFamilyIndices& vkQueueIndices() = 0;
    virtual const SwapchainSupportDetails& vkSwapchainSupport() = 0;
    virtual const ISwapchain* swapchain() = 0;
    virtual std::shared_ptr<ISwapchain> acquireSwapchain() = 0;
    virtual void invalidateSwapchain() = 0;
    virtual VkQueue vkGraphicsQueue() = 0;
    virtual VkQueue vkPresentQueue() = 0;
    virtual AllocationManager* allocMgr() = 0;
    virtual VkPhysicalDeviceProperties* vkDeviceProperties() = 0;
    virtual VkFormat preferredDepthFormat() = 0;
};

class HOTFISH_LOCAL ICudaDevice : public hotfish::CudaDevice, public IResourceOwner {

};

class HOTFISH_LOCAL ISemaphore : public hotfish::Semaphore, public IResourceOwner {
   public:
    IVulkanWindow* window;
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
    IVulkanWindow* window, IResourceOwner* owner);
HOTFISH_LOCAL hotfish::DescriptorSetBuilder* _newDescriptorSetBuilder(
    IVulkanWindow* window, IResourceOwner* owner,
    hotfish::ResourceGroup* resourceGroup);
HOTFISH_LOCAL ISwapchain* _newSwapchain(IVulkanWindow* window, int width,
                                        int height,
                                        ISwapchain* retiredSwapchain);
HOTFISH_LOCAL IRenderPass* _newRenderPass(IVulkanWindow* window,
                                          IResourceGroup* resourceGroup,
                                          int multisampleLevel);
HOTFISH_LOCAL IDrawContext* _newDrawContext(IVulkanWindow* window,
                                            VkCommandPool gfxCmdPool);
HOTFISH_LOCAL IBuffer* _newBuffer(IVulkanWindow* window,
                                  IResourceGroup* resourceGroup, size_t size,
                                  hotfish::BufferUsage usage);
HOTFISH_LOCAL IVulkanImage* _newImage(IVulkanWindow* window,
                                      IResourceGroup* resourceGroup,
                                      const ImageData* image);
HOTFISH_LOCAL IVulkanImage* _newImage(IVulkanWindow* window,
                                      IResourceGroup* resourceGroup,
                                      const hotfish::ImageDescriptor* descriptor,
                                      const char* data);
HOTFISH_LOCAL ISemaphore* _newSemaphore(IVulkanWindow* window,
                                        IResourceGroup* resourceGroup,
                                        uint64_t initialValue);

HOTFISH_LOCAL std::string base64_encode(const unsigned char* src, size_t len);
HOTFISH_LOCAL std::string base64_decode(std::string_view data, const size_t len);
HOTFISH_LOCAL std::string decode_data_uri(std::string_view uri);

HOTFISH_LOCAL std::vector<char> repack(const char* src, size_t stride, size_t count,
                                       hotfish::DType srcType, size_t srcDim,
                                       hotfish::DType dstType, size_t dstDim);

#endif
