set(hotfish_SOURCES
    util.cc 
    shaders.cc
    techniques.cc
    geometry.cc
    base64.cc
    window.cc
    cuda.cc 
    pipeline.cc 
    swapchain.cc 
    renderpass.cc 
    drawcontext.cc 
    buffer.cc
    descriptor.cc
    image.cc
    semaphore.cc
    tensor.cc
    tensor_cpu.cc
    physics.cc
    marionette_physics.cc
    rendergraph.cc
    rendergraph_build.cc
    default.vert
    default.frag
    horizon.vert
    horizon.frag
    transparent.vert
    transparent.frag
    interpass.vert
    interpass.frag
    parse_obj.cc 
    parse_gltf.cc
    blender.cc
)

if(CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_FLAGS "--expt-relaxed-constexpr")
    list(APPEND hotfish_SOURCES
        tensor_cuda.cu
        physics.cu
        marionette_physics.cu
        )
endif()

file(GLOB SHADERS *.vert *.frag *.comp)
foreach(SHADER IN LISTS SHADERS)
    get_filename_component(FILENAME ${SHADER} NAME)
    if(FILENAME IN_LIST hotfish_SOURCES)
        message("Will embed SPIRV for ${FILENAME}")
        add_custom_command(OUTPUT ${PROJECT_BINARY_DIR}/hotfish/${FILENAME}.spv
            COMMAND ${Vulkan_GLSLC_EXECUTABLE} ${SHADER} -o ${PROJECT_BINARY_DIR}/hotfish/${FILENAME}.spv
            DEPENDS ${SHADER}
            COMMENT "Compiling shader {$FILENAME}")
        list(APPEND SPV_SHADERS ${PROJECT_BINARY_DIR}/hotfish/${FILENAME}.spv)
    else()
        message("Will embed source for ${FILENAME}")
        list(APPEND SHADER_EMBEDDED ${SHADER})
    endif()
endforeach()
add_custom_target(spv_shaders ALL DEPENDS ${SPV_SHADERS})

include(FileEmbed)
FileEmbedSetup()
add_dependencies(file_embed spv_shaders)
foreach(SPV IN LISTS SPV_SHADERS)
    FileEmbedAdd(${SPV})
endforeach()
foreach(TXT IN LISTS SHADER_EMBEDDED)
    FileEmbedAdd(${TXT})
endforeach()
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/checker.png spv_shaders)

if(Python_FOUND)
    set(hotfish_SOURCES ${hotfish_SOURCES} python.cc)
else()
    message(WARNING "Building hotfish without Python bindings. If this isn't what you wanted, check whether the Python headers are installed.")
endif()

add_library(hotfish SHARED ${hotfish_SOURCES})
set_property(TARGET hotfish PROPERTY CXX_STANDARD 20)
set_target_properties(hotfish PROPERTIES PREFIX "")
target_compile_definitions(hotfish PUBLIC BUILDING_HOTFISH_DLL)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(hotfish PUBLIC -Wno-attributes)
endif()
if(CMAKE_CUDA_COMPILER)
    target_compile_definitions(hotfish PUBLIC BUILDING_HOTFISH_CUDA_SUPPORT)
endif()
# target_compile_definitions(hotfish PRIVATE HOTFISH_TRACE)
target_include_directories(hotfish 
    PUBLIC 
        ${PROJECT_SOURCE_DIR}/include 
        ${PROJECT_SOURCE_DIR}/extern/stb 
        ${PROJECT_SOURCE_DIR}/extern/dlpack/include
        ${json_SOURCE_DIR}/include
)
target_link_libraries(hotfish 
    PUBLIC ${Vulkan_LIBRARIES}
    PRIVATE 
        glfw
        glm::glm
        GPUOpen::VulkanMemoryAllocator
        file_embed
        glslang
        SPIRV
)
add_dependencies(hotfish spv_shaders ${file_embed_SOURCES})

if(CUDAToolkit_FOUND AND NOT MINGW)
    target_compile_definitions(hotfish PUBLIC BUILD_CUDA_SUPPORT)
    target_link_libraries(hotfish PRIVATE CUDA::cudart_static)
endif()
if(Python_FOUND)
    target_link_libraries(hotfish PRIVATE Python::Python pybind11::headers)
    if(WIN32)
        add_custom_command(TARGET hotfish POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:hotfish> ${PROJECT_BINARY_DIR}/samples/hotfish.pyd
        )
    endif()
endif()

add_custom_command(TARGET hotfish POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:hotfish> ${PROJECT_BINARY_DIR}/samples/hotfish${CMAKE_SHARED_LIBRARY_SUFFIX}
)
