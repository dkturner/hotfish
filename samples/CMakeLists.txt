add_executable(hello_triangle hello_triangle.cc)
target_link_libraries(hello_triangle PRIVATE hotfish)

add_executable(teapot teapot.cc)
target_link_libraries(teapot PRIVATE hotfish glm::glm)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/teapot.obj ${CMAKE_CURRENT_BINARY_DIR}/teapot.obj COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/dragon.jpg ${CMAKE_CURRENT_BINARY_DIR}/dragon.jpg COPYONLY)