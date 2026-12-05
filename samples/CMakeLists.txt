# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

add_executable(hello_triangle hello_triangle.cc)
target_link_libraries(hello_triangle PRIVATE hotfish)

add_executable(teapot teapot.cc)
target_link_libraries(teapot PRIVATE hotfish glm::glm)

add_executable(canvas_ui teapot.cc)
target_compile_definitions(canvas_ui PRIVATE HOTFISH_CANVAS_SAMPLE)
target_link_libraries(canvas_ui PRIVATE hotfish glm::glm)

add_executable(scene scene.cc)
target_link_libraries(scene PRIVATE hotfish glm::glm)

add_executable(custom_shader custom_shader.cc)
target_link_libraries(custom_shader PRIVATE hotfish glm::glm)

add_executable(cubemap_mirror cubemap_mirror.cc)
target_link_libraries(cubemap_mirror PRIVATE hotfish glm::glm)

add_executable(rigging rigging.cc)
target_link_libraries(rigging PRIVATE hotfish glm::glm)

set(cloth_collision_shader ${CMAKE_CURRENT_BINARY_DIR}/cloth_collision.comp.spv)
set(cloth_collision_embedded ${CMAKE_CURRENT_BINARY_DIR}/cloth_collision_comp_spv.c)
add_custom_command(OUTPUT "${cloth_collision_embedded}"
    BYPRODUCTS "${cloth_collision_shader}" "${CMAKE_CURRENT_BINARY_DIR}/cloth_collision_comp_spv.h"
    COMMAND "${Vulkan_GLSLC_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cloth_collision.comp" -o "${cloth_collision_shader}"
    COMMAND "${CMAKE_COMMAND}" -DRUN_FILE_EMBED_GENERATE=1
        "-DFILE_EMBED_GENERATE_PATH=${cloth_collision_shader}"
        "-DFILE_EMBED_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${PROJECT_SOURCE_DIR}/cmake/FileEmbed.cmake"
    DEPENDS cloth_collision.comp "${PROJECT_SOURCE_DIR}/cmake/FileEmbed.cmake"
    VERBATIM)
add_executable(cloth cloth.cc cloth_collision.cc "${cloth_collision_embedded}")
target_link_libraries(cloth PRIVATE hotfish glm::glm)

add_executable(rigidbody rigidbody.cc)
target_link_libraries(rigidbody PRIVATE hotfish)

if(HOTFISH_BUILD_CUDA_KERNELS)
    set(CMAKE_CUDA_FLAGS "--expt-relaxed-constexpr")
    
    add_executable(cuda_interop cuda_interop.cu)
    target_link_libraries(cuda_interop PRIVATE hotfish)

    add_executable(runge_kutta runge_kutta.cu)
    target_link_libraries(runge_kutta PRIVATE hotfish glm::glm)
endif()

set(FILES_TO_COPY
    teapot.obj
    dragon.png
    hand.gltf
    hand.bin
    ball.gltf
    ball.bin
    rkmodes.gltf
    rkmodes.bin
    physicsModes.png
    low_poly_rigged_human.glb
    basic-male-cc.blend
    basic-male-collision.sdf
    hello_triangle.py
    teapot.py
    canvas-ui.xml
    canvas-ui.css
    learn_to_walk/walker.py
    learn_to_walk/train.py
    learn_to_walk/view.py
    learn_to_walk/demo.py
    learn_to_walk/hud.xml
    learn_to_walk/hud.css
    learn_to_walk/README.md
    neural_field/neural_field.py
    neural_field/panel.xml
    neural_field/panel.css
    neural_field/field.vert
    neural_field/field.frag
    neural_field/README.md
)

foreach(FN ${FILES_TO_COPY})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${FN} ${CMAKE_CURRENT_BINARY_DIR}/${FN} COPYONLY)
endforeach()
