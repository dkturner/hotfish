// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#include "common.hpp"

class VulkanTimelineSemaphore : public ISemaphore {
   public:
    VulkanTimelineSemaphore(IVulkanDevice* window, IResourceGroup* resourceGroup, uint64_t initialValue) {
        VkExportSemaphoreCreateInfo exportable{
            .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            .pNext = nullptr,
            .handleTypes =
#ifdef _WIN64
                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT |
                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT
#else
                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
#endif
        };
        VkSemaphoreTypeCreateInfo tci {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .pNext = dynamic_cast<IVulkanWindow*>(window) ? &exportable : nullptr,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = initialValue,
        };
        VkSemaphoreCreateInfo ci {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &tci,
            .flags = 0
        };
        if (vkCreateSemaphore(window->vkDevice, &ci, nullptr, &this->vkSemaphore) != VK_SUCCESS)
            throw std::runtime_error("Failed to create semaphore");
        this->window = window;
    }

    void signal(uint64_t value) override {
        VkSemaphoreSignalInfo signalInfo {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .pNext = nullptr,
            .semaphore = vkSemaphore,
            .value = value
        };
        vkSignalSemaphore(window->vkDevice, &signalInfo);
    }

    uint64_t value() const override {
        uint64_t value;
        if (vkGetSemaphoreCounterValue(window->vkDevice, vkSemaphore, &value) != VK_SUCCESS)
            throw std::runtime_error("error fetching semaphore value");
        return value;
    }

    void dispose(bool disposing) override {
        ltrace();
        vkDestroySemaphore(window->vkDevice, vkSemaphore, nullptr);
    }

    virtual ~VulkanTimelineSemaphore() {
        ltrace();
        static_cast<IResourceOwner*>(this)->dispose();
    }
};

ISemaphore* _newSemaphore(IVulkanDevice* window,
                          IResourceGroup* resourceGroup,
                          uint64_t initialValue) {
    return new VulkanTimelineSemaphore(window, resourceGroup, initialValue);
}

namespace hotfish {
    HOTFISH_PUBLIC bool Semaphore::wait(Semaphore** semaphores, uint64_t* values, size_t count,
                                        bool wait_any, uint64_t timeout_ns) {
        if (count <= 0)
            return true;
        std::vector<VkSemaphore> list(count);
        for (int i = 0; i < count; ++ i)
            list[i] = static_cast<ISemaphore*>(semaphores[i])->vkSemaphore;
        VkSemaphoreWaitInfo waitInfo {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .pNext = nullptr,
            .flags =  wait_any ? VK_SEMAPHORE_WAIT_ANY_BIT : 0u,
            .semaphoreCount = (uint32_t)count,
            .pSemaphores = list.data(),
            .pValues = values
        };
        auto result = vkWaitSemaphores(
            static_cast<ISemaphore*>(semaphores[0])->window->vkDevice,
             &waitInfo, timeout_ns);
        if (result == VK_SUCCESS)
            return true;
        if (result == VK_TIMEOUT)
            return false;
        throw std::runtime_error("Vulkan error waiting for semaphores");
    }
} // namespace hotfish
