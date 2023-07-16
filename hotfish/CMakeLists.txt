add_library(hotfish util.cc window.cc pipeline.cc)
target_include_directories(hotfish PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/extern/libshaderc/include)
target_link_libraries(hotfish PUBLIC ${Vulkan_LIBRARIES} glfw shaderc)