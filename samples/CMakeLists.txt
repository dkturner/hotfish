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

add_executable(cloth cloth.cc cloth_collision.cc cloth_walk.cc)
target_link_libraries(cloth PRIVATE hotfish glm::glm)

add_executable(cloth_belt cloth_belt.cc cloth_solvers.cc cloth_collision.cc cloth_walk.cc)
target_link_libraries(cloth_belt PRIVATE hotfish glm::glm)

add_executable(rigidbody rigidbody.cc)
target_link_libraries(rigidbody PRIVATE hotfish)

if(HOTFISH_BUILD_CUDA_INTEROP_SAMPLE)
    add_executable(cuda_interop cuda_interop.cu)
    target_link_libraries(cuda_interop PRIVATE hotfish)
endif()

set(FILES_TO_COPY
    teapot.obj
    dragon.png
    hand.gltf
    hand.bin
    ball.gltf
    ball.bin
    low_poly_rigged_human.glb
    basic-male-cc.blend
    basic-male-collision.sdf
    hello_triangle.py
    background_loading.py
    jelly_cube.py
    spline_cloth.py
    inverse_fabric.py
    markdown_editor.py
    csg_editor.py
    physics_coupling.py
    sph_bowl.py
    duck.blend
    cloth_dat.py
    cloth_belt.py
    benchmark_poncho.py
    cosserat_rods.py
    inverse_rods.py
    robot_camera.py
    indirect_draws.py
    render_profile.py
    gltf_materials.py
    shadows.py
    hdr_environment.py
    robot_camera.urdf
    differentiable_walker.py
    articulated_wheel.py
    teapot.py
    show_blender.py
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

# The DAT demo shares the cloth tutorial's mesh, renderer and walk cycle.
foreach(module IN ITEMS cloth cloth_walk cloth_collision cloth_ogc)
    configure_file(${PROJECT_SOURCE_DIR}/doc/tutorial/examples/${module}.py
                   ${CMAKE_CURRENT_BINARY_DIR}/${module}.py COPYONLY)
endforeach()
