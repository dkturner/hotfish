# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

if(MINGW)
    find_library(HOTFISH_EXPAT_ARCHIVE NAMES libexpat.a REQUIRED)
    set(EXPAT_LIBRARY "${HOTFISH_EXPAT_ARCHIVE}")
    set(EXPAT_LIBRARY_RELEASE "${HOTFISH_EXPAT_ARCHIVE}")
    set(EXPAT_LIBRARY_DEBUG "${HOTFISH_EXPAT_ARCHIVE}")
endif()
find_package(EXPAT MODULE REQUIRED)
# Other dependencies can put a different expat.h ahead of the system headers.
set_source_files_properties(canvas.cc urdf.cc PROPERTIES
    COMPILE_DEFINITIONS "HOTFISH_EXPAT_HEADER=\"${EXPAT_INCLUDE_DIR}/expat.h\"")

if(NOT MSVC)
    set_source_files_properties(video_codecs.c video_mp4.c PROPERTIES COMPILE_OPTIONS "-O3;-fvisibility=hidden")
endif()

set(hotfish_SOURCES
    util.cc 
    shaders.cc
    fragment.cc
    ray.cc
    techniques.cc
    spline.cc
    geometry.cc
    geometry_boolean.cc
    geometry_edit.cc
    geometry_sdf.cc
    geometry_subdivision.cc
    geometry_validation.cc
    base64.cc
    window.cc
    video.cc
    video_vulkan.cc
    video_codecs.c
    video_mp4.c
    video.comp
    cuda.cc 
    cuda_buffer.cc
    pipeline.cc 
    compute.cc
    visibility.cc
    visibility_scan.comp
    visibility_scatter.comp
    swapchain.cc 
    renderpass.cc 
    drawcontext.cc 
    buffer.cc
    upload.cc
    buffer_access.cc
    descriptor.cc
    image.cc
    semaphore.cc
    tensor_program.cc
    tensor_stream.cc
    tensor_graph.cc
    rollout.cc
    tensor_sdf.cc
    tensor_sdf.comp
    physics.cc
    physics_fabric.cc
    shader_kernel.cc
    tetrahedral.cc
    surface.cc
    particles.cc
    robot.cc
    urdf.cc
    vertex.cc
    fabric_elements.cc
    spline_sample.comp
    physics_sdf.cc
    physics.comp
    physics_proximity.comp
    physics_particles.comp
    physics_candidates.comp
    physics_pairs_backward.comp
    physics_vertex.comp
    physics_rods.comp
    physics_surface_sdf.comp
    physics_kinematic.comp
    planar_physics.cc
    articulated.cc
    rendergraph.cc
    environment.cc
    postprocessing.cc
    sensor.cc
    motion.frag
    deformed_motion.vert
    remember_positions.comp
    rendergraph_build.cc
    scene_animation.cc
    rigging.cc
    kinematics.cc
    rig_solver.cc
    rig_pose.comp
    rig_skin.comp
    canvas.cc
    canvas_renderer.cc
    canvas.vert
    canvas.frag
    canvas_composite.vert
    canvas_composite.frag
    canvas_composite_msaa.frag
    view.frag
    view_msaa.frag
    temporal.frag
    highlights.frag
    post.frag
    shadow_bounds.comp
    shadow_fit.comp
    shadow.vert
    shadow.frag
    interpass.vert
    interpass.frag
    parse_obj.cc 
    parse_gltf.cc
    blender.cc
)

file(GLOB SHADERS *.vert *.frag *.comp)
foreach(SHADER IN LISTS SHADERS)
    get_filename_component(FILENAME ${SHADER} NAME)
    if(FILENAME IN_LIST hotfish_SOURCES)
        message("Will embed SPIRV for ${FILENAME}")
        set(shader_dependencies ${SHADER})
        if(FILENAME STREQUAL "physics.comp")
            list(APPEND shader_dependencies physics_soft.glsl closest_features.glsl)
        endif()
        if(FILENAME STREQUAL "physics.comp" OR FILENAME STREQUAL "physics_rods.comp")
            list(APPEND shader_dependencies quaternion.glsl)
        endif()
        if(FILENAME STREQUAL "physics_vertex.comp" OR FILENAME STREQUAL "physics_proximity.comp")
            list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/displacement.glsl")
        endif()
        if(FILENAME STREQUAL "physics_proximity.comp")
            list(APPEND shader_dependencies closest_features.glsl contact_blocks.glsl)
        endif()
        if(FILENAME STREQUAL "physics.comp" OR FILENAME STREQUAL "tensor_sdf.comp"
           OR FILENAME STREQUAL "physics_surface_sdf.comp")
            list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/sdf_sampling.glsl")
        endif()
        if(FILENAME STREQUAL "post.frag" OR FILENAME STREQUAL "view.frag" OR FILENAME STREQUAL "view_msaa.frag")
            list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/view_transform.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/hsv.glsl")
        endif()
        add_custom_command(OUTPUT ${PROJECT_BINARY_DIR}/hotfish/${FILENAME}.spv
            COMMAND ${Vulkan_GLSLC_EXECUTABLE} ${SHADER} -o ${PROJECT_BINARY_DIR}/hotfish/${FILENAME}.spv
            DEPENDS ${shader_dependencies}
            COMMENT "Compiling shader {$FILENAME}")
        list(APPEND SPV_SHADERS ${PROJECT_BINARY_DIR}/hotfish/${FILENAME}.spv)
    else()
        message("Will embed source for ${FILENAME}")
        list(APPEND SHADER_EMBEDDED ${SHADER})
    endif()
endforeach()
# Build separate consumers of the same BVH traversal for feature output and motion limits.
set(pairs_spv ${PROJECT_BINARY_DIR}/hotfish/physics_pairs.comp.spv)
add_custom_command(OUTPUT ${pairs_spv}
    COMMAND ${Vulkan_GLSLC_EXECUTABLE} -DOUTPUT_PAIRS ${CMAKE_CURRENT_SOURCE_DIR}/physics_proximity.comp -o ${pairs_spv}
    DEPENDS physics_proximity.comp closest_features.glsl contact_pairs.glsl displacement.glsl)
list(APPEND SPV_SHADERS ${pairs_spv})

set(dat_spv ${PROJECT_BINARY_DIR}/hotfish/physics_dat.comp.spv)
add_custom_command(OUTPUT ${dat_spv}
    COMMAND ${Vulkan_GLSLC_EXECUTABLE} -DDIVIDE_AND_TRUNCATE ${CMAKE_CURRENT_SOURCE_DIR}/physics_proximity.comp -o ${dat_spv}
    DEPENDS physics_proximity.comp closest_features.glsl planar_dat.glsl displacement.glsl)
list(APPEND SPV_SHADERS ${dat_spv})

set(rod_backward_spv ${PROJECT_BINARY_DIR}/hotfish/physics_rods_backward.comp.spv)
add_custom_command(OUTPUT ${rod_backward_spv}
    COMMAND ${Vulkan_GLSLC_EXECUTABLE} -DROD_BACKWARD ${CMAKE_CURRENT_SOURCE_DIR}/physics_rods.comp -o ${rod_backward_spv}
    DEPENDS physics_rods.comp quaternion.glsl rod_adjoint.glsl)
list(APPEND SPV_SHADERS ${rod_backward_spv})

# Compile the cooperative variants separately to keep shared-memory resources
# and register pressure out of the one-invocation-per-world batch pipeline.
foreach(schedule IN ITEMS rigid busy)
    string(TOUPPER "${schedule}" schedule_define)
    set(schedule_spv ${PROJECT_BINARY_DIR}/hotfish/physics_${schedule}.comp.spv)
    add_custom_command(OUTPUT ${schedule_spv}
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} -DCOOPERATIVE_${schedule_define} ${CMAKE_CURRENT_SOURCE_DIR}/physics.comp -o ${schedule_spv}
        DEPENDS physics.comp physics_soft.glsl closest_features.glsl physics_${schedule}.glsl sdf_sampling.glsl quaternion.glsl)
    list(APPEND SPV_SHADERS ${schedule_spv})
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
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/element_schedule.glsl)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/quaternion.glsl)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/hsv.glsl)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/shaders.procedural.glsl)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/shaders.ray.glsl)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/checker.png spv_shaders)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-Regular.png)
FileEmbedAdd(${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-Regular.json)

set(open_sans_notices
    ${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-LICENSE.txt
    ${CMAKE_CURRENT_SOURCE_DIR}/fonts/OpenSans-NOTICE.txt
)
add_library(hotfish SHARED ${hotfish_SOURCES})
add_library(hotfish::hotfish ALIAS hotfish)
if(WIN32)
    target_sources(hotfish PRIVATE platform_windows.cc)
    target_link_libraries(hotfish PRIVATE ole32 shell32 uuid)
elseif(APPLE)
    target_sources(hotfish PRIVATE platform_macos.cc)
    set_source_files_properties(platform_macos.cc PROPERTIES LANGUAGE OBJCXX COMPILE_OPTIONS -fobjc-arc)
    set_target_properties(hotfish PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES)
    target_link_libraries(hotfish PRIVATE "-framework AppKit")
elseif(UNIX)
    target_sources(hotfish PRIVATE platform_linux.cc)
    if(GLFW_BUILD_X11)
        find_package(X11 REQUIRED COMPONENTS xcb)
        target_sources(hotfish PRIVATE platform_x11.cc)
        target_include_directories(hotfish PRIVATE "${X11_xcb_INCLUDE_PATH}")
        target_link_libraries(hotfish PRIVATE X11::X11 ${CMAKE_DL_LIBS})
        target_compile_definitions(hotfish PRIVATE HOTFISH_DRAG_X11)
    endif()
    if(GLFW_BUILD_WAYLAND)
        # The originating button serial and seat belong to GLFW. Compile this adapter
        # with GLFW's private backend definitions and its loaded Wayland client API.
        target_sources(glfw PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/platform_wayland.cc")
        target_compile_features(glfw PRIVATE cxx_std_20)
        target_compile_definitions(hotfish PRIVATE HOTFISH_DRAG_WAYLAND)
    endif()
endif()
set_target_properties(hotfish PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
)
target_compile_features(hotfish PUBLIC cxx_std_20)
target_compile_definitions(hotfish PRIVATE BUILDING_HOTFISH_DLL)
if(MINGW)
    target_compile_definitions(hotfish PRIVATE XML_STATIC)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(hotfish PRIVATE -Wno-attributes)
endif()
# target_compile_definitions(hotfish PRIVATE HOTFISH_TRACE)
target_include_directories(hotfish 
    PUBLIC 
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${PROJECT_SOURCE_DIR}/extern/stb
)
target_link_libraries(hotfish 
    PUBLIC Threads::Threads
    PRIVATE 
        glfw
        Vulkan::Vulkan
        glm::glm
        GPUOpen::VulkanMemoryAllocator
        file_embed
        EXPAT::EXPAT
        glslang
        nlohmann_json::nlohmann_json
        manifold
        libzstd_static
)
add_dependencies(hotfish spv_shaders ${file_embed_SOURCES})

if(HOTFISH_BUILD_CUDA_INTEROP)
    target_compile_definitions(hotfish PRIVATE BUILD_CUDA_SUPPORT)
    target_link_libraries(hotfish PRIVATE CUDA::cudart_static)
endif()

include(CMakePackageConfigHelpers)
set(hotfish_config_destination "${CMAKE_INSTALL_LIBDIR}/cmake/hotfish")
configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/hotfishConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/hotfishConfig.cmake" INSTALL_DESTINATION "${hotfish_config_destination}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/hotfishConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMinorVersion)

if(WIN32)
    set(hotfish_runtime_set RUNTIME_DEPENDENCY_SET hotfish_runtime)
endif()
install(TARGETS hotfish EXPORT hotfishTargets ${hotfish_runtime_set}
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT sdk
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk)
if(WIN32)
    get_filename_component(hotfish_toolchain_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    set(hotfish_runtime_dependencies
        DIRECTORIES "${hotfish_toolchain_bin}"
        PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-" "^vulkan-1[.]dll$"
        POST_EXCLUDE_REGEXES "[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\]")
    install(RUNTIME_DEPENDENCY_SET hotfish_runtime ${hotfish_runtime_dependencies}
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT sdk)
    if(HOTFISH_BUILD_PYTHON)
        install(RUNTIME_DEPENDENCY_SET hotfish_runtime ${hotfish_runtime_dependencies}
            RUNTIME DESTINATION hotfish COMPONENT python)
        if(MINGW AND EXISTS "${hotfish_toolchain_bin}/vulkan-1.dll")
            install(FILES "${hotfish_toolchain_bin}/vulkan-1.dll" DESTINATION hotfish COMPONENT python)
            install(FILES "${hotfish_toolchain_bin}/../share/licenses/vulkan-loader/LICENSE"
                DESTINATION hotfish/licenses RENAME Vulkan-Loader-LICENSE.txt COMPONENT python OPTIONAL)
        endif()
    endif()
endif()
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/hotfish" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT sdk)
install(EXPORT hotfishTargets NAMESPACE hotfish:: DESTINATION "${hotfish_config_destination}" COMPONENT sdk)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/hotfishConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/hotfishConfigVersion.cmake"
    DESTINATION "${hotfish_config_destination}" COMPONENT sdk)

set(hotfish_notice_dir "${CMAKE_CURRENT_BINARY_DIR}/licenses")
configure_file("${PROJECT_SOURCE_DIR}/LICENSE" "${hotfish_notice_dir}/Hotfish-LICENSE.txt" COPYONLY)
foreach(notice IN ITEMS NOTICE THIRD_PARTY_LICENSES.txt)
    configure_file("${PROJECT_SOURCE_DIR}/${notice}" "${hotfish_notice_dir}/${notice}" COPYONLY)
endforeach()
configure_file("${PROJECT_SOURCE_DIR}/extern/glfw3/LICENSE.md" "${hotfish_notice_dir}/GLFW-LICENSE.md" COPYONLY)
configure_file("${PROJECT_SOURCE_DIR}/extern/glm/copying.txt" "${hotfish_notice_dir}/GLM-LICENSE.txt" COPYONLY)
configure_file("${PROJECT_SOURCE_DIR}/extern/VulkanMemoryAllocator/LICENSE.txt"
    "${hotfish_notice_dir}/VulkanMemoryAllocator-LICENSE.txt" COPYONLY)
foreach(codec IN ITEMS minih264 minimp4)
    configure_file("${PROJECT_SOURCE_DIR}/extern/${codec}/LICENSE" "${hotfish_notice_dir}/${codec}-LICENSE.txt" COPYONLY)
endforeach()
configure_file("${PROJECT_SOURCE_DIR}/extern/stb/LICENSE" "${hotfish_notice_dir}/stb-LICENSE.txt" COPYONLY)
configure_file("${PROJECT_SOURCE_DIR}/extern/dlpack/LICENSE" "${hotfish_notice_dir}/DLPack-LICENSE.txt" COPYONLY)
configure_file("${zstd_SOURCE_DIR}/LICENSE" "${hotfish_notice_dir}/Zstandard-LICENSE.txt" COPYONLY)
if(json_SOURCE_DIR)
    configure_file("${json_SOURCE_DIR}/LICENSE.MIT" "${hotfish_notice_dir}/nlohmann-json-LICENSE.txt" COPYONLY)
endif()
if(HOTFISH_BUILD_CUDA_INTEROP)
    find_file(hotfish_cuda_notice NAMES LICENSE EULA.txt
        PATHS "${CUDAToolkit_LIBRARY_ROOT}" "${CUDAToolkit_TARGET_DIR}" NO_DEFAULT_PATH NO_CACHE)
    if(NOT hotfish_cuda_notice AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_file(hotfish_cuda_notice NAMES copyright
            PATHS /usr/share/doc/nvidia-cuda-dev NO_DEFAULT_PATH NO_CACHE)
    endif()
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The Linux distribution build links libraries from Ubuntu's development packages.
    foreach(package IN ITEMS glslang-dev spirv-tools libexpat1 libvulkan1 nlohmann-json3-dev)
        set(notice "/usr/share/doc/${package}/copyright")
        if(EXISTS "${notice}")
            configure_file("${notice}" "${hotfish_notice_dir}/${package}-copyright.txt" COPYONLY)
        endif()
    endforeach()
endif()
if(MINGW)
    set(hotfish_toolchain_licenses "${hotfish_toolchain_bin}/../share/licenses")
    foreach(package IN ITEMS gcc-libs libwinpthread expat glslang spirv-tools nlohmann-json)
        if(IS_DIRECTORY "${hotfish_toolchain_licenses}/${package}")
            file(COPY "${hotfish_toolchain_licenses}/${package}" DESTINATION "${hotfish_notice_dir}")
        endif()
    endforeach()
endif()
install(DIRECTORY "${hotfish_notice_dir}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/hotfish" COMPONENT sdk)
install(FILES ${open_sans_notices} DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/hotfish" COMPONENT sdk)
if(HOTFISH_BUILD_CUDA_INTEROP AND hotfish_cuda_notice)
    install(FILES "${hotfish_cuda_notice}" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/hotfish"
        RENAME NVIDIA-CUDA-LICENSE.txt COMPONENT sdk)
endif()
if(HOTFISH_BUILD_PYTHON)
    install(DIRECTORY "${hotfish_notice_dir}/" DESTINATION hotfish/licenses COMPONENT python)
    install(FILES ${open_sans_notices} DESTINATION hotfish/licenses COMPONENT python)
    install(FILES "${PROJECT_SOURCE_DIR}/extern/pybind11/LICENSE" DESTINATION hotfish/licenses
        RENAME pybind11-LICENSE.txt COMPONENT python)
    if(HOTFISH_BUILD_CUDA_INTEROP AND hotfish_cuda_notice)
        install(FILES "${hotfish_cuda_notice}" DESTINATION hotfish/licenses
            RENAME NVIDIA-CUDA-LICENSE.txt COMPONENT python)
    endif()
endif()

if(HOTFISH_BUILD_SAMPLES)
    foreach(notice IN LISTS open_sans_notices)
        get_filename_component(filename "${notice}" NAME)
        configure_file("${notice}" "${PROJECT_BINARY_DIR}/samples/fonts/${filename}" COPYONLY)
    endforeach()
    set(hotfish_sample_library_name "$<TARGET_FILE_NAME:hotfish>")
    if(UNIX)
        set(hotfish_sample_library_name "$<TARGET_SONAME_FILE_NAME:hotfish>")
    endif()
    add_custom_command(TARGET hotfish POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:hotfish>
                "${PROJECT_BINARY_DIR}/samples/${hotfish_sample_library_name}"
    )
endif()
