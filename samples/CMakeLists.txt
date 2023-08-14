add_executable(hello_triangle hello_triangle.cc)
target_link_libraries(hello_triangle PRIVATE hotfish)

add_executable(teapot teapot.cc)
target_link_libraries(teapot PRIVATE hotfish glm::glm)

add_executable(scene scene.cc)
target_link_libraries(scene PRIVATE hotfish glm::glm)

set(FILES_TO_COPY
    teapot.obj
    dragon.jpg
    hello_triangle.py
    teapot.py
)
foreach(FN ${FILES_TO_COPY})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${FN} ${CMAKE_CURRENT_BINARY_DIR}/${FN} COPYONLY)
endforeach()
