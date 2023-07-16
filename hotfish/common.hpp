#ifdef HOTFISH_SAUCE

#include <set>
#include <vulkan/vulkan.h>

class IResourcePool {
public:
    virtual ~IResourcePool();

    bool disposed() const {
        return this->isDisposed;
    }

    void dispose();
    void attach(IResourcePool* child);
    void detach(IResourcePool* child);

protected:
    virtual void dispose(bool disposing) = 0;

private:
    bool isDisposed;
    IResourcePool* parent;
    std::set<IResourcePool*> children;
};


class IVulkanPipeline : public hotfish::Pipeline {
public:
    virtual VkRenderPass vkRenderPass() const = 0;
    virtual VkPipeline vkPipeline() const = 0;
};

hotfish::PipelineBuilder* _newBuilder(VkDevice device,  VkFormat swapChainImageFormat, VkExtent2D swapChainExtent);

#endif