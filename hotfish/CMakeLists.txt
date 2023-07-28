add_library(hotfish SHARED 
    util.cc 
    window.cc 
    pipeline.cc 
    swapchain.cc 
    renderpass.cc 
    drawcontext.cc 
    parse_obj.cc 
    buffer.cc
)
target_include_directories(hotfish PUBLIC ${PROJECT_SOURCE_DIR}/include shaderc)
target_link_libraries(hotfish PUBLIC ${Vulkan_LIBRARIES} PRIVATE glfw shaderc glm::glm GPUOpen::VulkanMemoryAllocator)
