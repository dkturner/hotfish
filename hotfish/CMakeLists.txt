find_package(EXPAT REQUIRED)

set(hotfish_SOURCES
    util.cc 
    shaders.cc
    techniques.cc
    geometry.cc
    base64.cc
    window.cc
    cuda.cc 
    pipeline.cc 
    compute.cc
    swapchain.cc 
    renderpass.cc 
    drawcontext.cc 
    buffer.cc
    descriptor.cc
    image.cc
    semaphore.cc
    tensor.cc
    tensor_program.cc
    tensor_cpu.cc
    physics.cc
    marionette_physics.cc
    rendergraph.cc
    rendergraph_build.cc
    canvas.cc
    canvas_renderer.cc
    canvas.vert
    canvas.frag
    canvas_composite.vert
    canvas_composite.frag
    canvas_composite_msaa.frag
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
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-Regular.png)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-Regular.json)

set(open_sans_notices
    ${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-LICENSE.txt
    ${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-NOTICE.txt
)
if(HOTFISH_BUILD_PYTHON)
    install(FILES ${open_sans_notices} DESTINATION hotfish/licenses)
endif()

add_library(hotfish SHARED ${hotfish_SOURCES})
target_compile_features(hotfish PUBLIC cxx_std_20)
target_compile_definitions(hotfish PUBLIC BUILDING_HOTFISH_DLL)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(hotfish PUBLIC -Wno-attributes)
endif()
if(CMAKE_CUDA_COMPILER)
    target_compile_definitions(hotfish PUBLIC BUILDING_HOTFISH_CUDA_SUPPORT)
    set_property(TARGET hotfish PROPERTY CUDA_STANDARD 20)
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
        EXPAT::EXPAT
        glslang
        SPIRV
)
add_dependencies(hotfish spv_shaders ${file_embed_SOURCES})

if(CUDAToolkit_FOUND AND NOT MINGW)
    target_compile_definitions(hotfish PUBLIC BUILD_CUDA_SUPPORT)
    target_link_libraries(hotfish PRIVATE CUDA::cudart_static)
endif()

if(HOTFISH_BUILD_SAMPLES)
    foreach(notice IN LISTS open_sans_notices)
        get_filename_component(filename "${notice}" NAME)
        configure_file("${notice}" "${PROJECT_BINARY_DIR}/samples/fonts/${filename}" COPYONLY)
    endforeach()
    add_custom_command(TARGET hotfish POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:hotfish> ${PROJECT_BINARY_DIR}/samples/
    )
endif()
