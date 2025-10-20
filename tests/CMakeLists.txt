cmake_minimum_required(VERSION 3.11)

project(hotfish_tests)

add_executable(geometry_tests geometry_tests.cc)
target_include_directories(geometry_tests PRIVATE ${PROJECT_SOURCE_DIR}/../include)
set_target_properties(geometry_tests PROPERTIES CXX_STANDARD 20)
target_link_libraries(geometry_tests PRIVATE hotfish)

enable_testing()
add_test(NAME geometry_tests COMMAND geometry_tests)
