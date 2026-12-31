# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.11)

project(hotfish_tests)

set(test_LIST
    api
    direct
    geometry
    blender
    threading
    linalg
    tensor_program
    resource_lifetime
    uploads
    canvas
    kinematics
)

enable_testing()

# Opt-in GPU measurements, independent of the correctness suite.
add_executable(tensor_benchmark EXCLUDE_FROM_ALL tensor_benchmark.cc)
target_link_libraries(tensor_benchmark PRIVATE hotfish glfw Vulkan::Vulkan GPUOpen::VulkanMemoryAllocator)

foreach(TEST IN LISTS test_LIST)
    add_executable(${TEST}_tests ${TEST}_tests.cc)
    target_include_directories(${TEST}_tests PRIVATE ${PROJECT_SOURCE_DIR}/../include)
    set_target_properties(${TEST}_tests PROPERTIES CXX_STANDARD 20)
    target_link_libraries(${TEST}_tests PRIVATE hotfish)
    if("${TEST}" STREQUAL "tensor_program")
        set(test_cases)
        foreach(group IN ITEMS autodiff joints plane_friction sdf_friction execution math shapes types dynamic control cuda)
            set(test_case tensor_program_tests_${group})
            add_test(NAME ${test_case} COMMAND tensor_program_tests ${group})
            list(APPEND test_cases ${test_case})
        endforeach()
        set_tests_properties(${test_cases} PROPERTIES
            SKIP_RETURN_CODE 77
            TIMEOUT 30
            FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
        # The rigid joints case compiles the physics shader on first use, which is slow on software Vulkan.
        set_tests_properties(tensor_program_tests_joints PROPERTIES PROCESSORS 2 TIMEOUT 60)
    else()
        set(test_cases ${TEST}_tests)
        add_test(NAME ${TEST}_tests COMMAND ${TEST}_tests)
    endif()
    if(WIN32)
        set_tests_properties(${test_cases} PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:hotfish>")
    endif()
endforeach()

set_tests_properties(api_tests PROPERTIES SKIP_RETURN_CODE 77
    FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")

target_link_libraries(blender_tests PRIVATE glm::glm)
target_compile_definitions(blender_tests PRIVATE
    HOTFISH_BLENDER_TEST_ASSET="${PROJECT_SOURCE_DIR}/../samples/basic-male-cc.blend"
    HOTFISH_BLENDER_5_TEST_ASSET="${CMAKE_CURRENT_SOURCE_DIR}/assets/blender/textured.blend")

target_compile_definitions(canvas_tests PRIVATE
    HOTFISH_CANVAS_TEST_ASSETS="${PROJECT_SOURCE_DIR}/../samples"
    HOTFISH_CANVAS_TEST_FONTS="${PROJECT_SOURCE_DIR}/../hotfish/fonts")
add_test(NAME canvas_vulkan_tests COMMAND canvas_tests --vulkan)
if(WIN32)
    set_tests_properties(canvas_vulkan_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:hotfish>")
endif()
set_tests_properties(canvas_vulkan_tests PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 30
    FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")

add_test(NAME kinematics_vulkan_tests COMMAND kinematics_tests --vulkan)
if(WIN32)
    set_tests_properties(kinematics_vulkan_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:hotfish>")
endif()
set_tests_properties(kinematics_vulkan_tests PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 30
    FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")

set_tests_properties(direct_tests uploads_tests PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 30
    FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")

set_tests_properties(resource_lifetime_tests PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 30
    FAIL_REGULAR_EXPRESSION "Validation Error")

if(TARGET cloth)
    add_test(NAME cloth_collision_tests COMMAND cloth --test-collision)
    set_tests_properties(cloth_collision_tests PROPERTIES
        WORKING_DIRECTORY "$<TARGET_PROPERTY:cloth,BINARY_DIR>"
        SKIP_RETURN_CODE 77
        TIMEOUT 30
        FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
endif()

if(TARGET cloth_belt)
    # Walk after release. Both bights must remain in contact and the belt
    # must still touch the poncho above the hips.
    add_test(NAME cloth_belt_walk COMMAND cloth_belt --headless --frames 180)
    set_tests_properties(cloth_belt_walk PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
        FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD|free .* 0 (cloth|knot)|free .*waist height 0[.]")
endif()
