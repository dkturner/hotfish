# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(hotfish_sdk_consumer LANGUAGES CXX)

find_package(hotfish CONFIG REQUIRED)
add_executable(sdk_consumer main.cc)
target_link_libraries(sdk_consumer PRIVATE hotfish::hotfish)

enable_testing()
add_test(NAME sdk_consumer COMMAND sdk_consumer)
set_tests_properties(sdk_consumer PROPERTIES
    TIMEOUT 120
    FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
