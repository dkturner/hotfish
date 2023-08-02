add_library(hotfish SHARED 
    util.cc 
    window.cc 
    pipeline.cc 
    swapchain.cc 
    renderpass.cc 
    drawcontext.cc 
    parse_obj.cc 
    buffer.cc
    descriptor.cc
    image.cc
)
set_property(TARGET hotfish PROPERTY CXX_STANDARD 17)
# target_compile_definitions(hotfish PRIVATE HOTFISH_TRACE)
target_include_directories(hotfish PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/extern/stb shaderc)
target_link_libraries(hotfish PUBLIC ${Vulkan_LIBRARIES} PRIVATE glfw shaderc glm::glm GPUOpen::VulkanMemoryAllocator)
