cmake_minimum_required(VERSION 3.11)

project(hotfish_tests)

set(test_LIST
    geometry
    threading
    linalg
    tensor
)

enable_testing()

foreach(TEST IN LISTS test_LIST)
    add_executable(${TEST}_tests ${TEST}_tests.cc)
    target_include_directories(${TEST}_tests PRIVATE ${PROJECT_SOURCE_DIR}/../include)
    set_target_properties(${TEST}_tests PROPERTIES CXX_STANDARD 20)
    target_link_libraries(${TEST}_tests PRIVATE hotfish)
    add_test(NAME ${TEST}_tests COMMAND ${TEST}_tests)
endforeach()
