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

add_executable(rigging rigging.cc)
target_link_libraries(rigging PRIVATE hotfish glm::glm)

add_executable(cloth cloth.cc)
target_link_libraries(cloth PRIVATE hotfish glm::glm)

add_executable(rigidbody rigidbody.cc)
target_link_libraries(rigidbody PRIVATE hotfish)

if(CMAKE_CUDA_COMPILER)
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
    hello_triangle.py
    teapot.py
    canvas-ui.xml
    canvas-ui.css
    fonts/OpenSans-Regular.png
    fonts/OpenSans-Regular.json
    fonts/OpenSans-LICENSE.txt
    fonts/OpenSans-NOTICE.txt
)

foreach(FN ${FILES_TO_COPY})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${FN} ${CMAKE_CURRENT_BINARY_DIR}/${FN} COPYONLY)
endforeach()
