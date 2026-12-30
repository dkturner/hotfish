# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

# Standalone experiment, deliberately outside the Hotfish build and wheel.
cmake_minimum_required(VERSION 3.20)
project(minih264_eval LANGUAGES C CXX)

set(MINIH264_DIR "" CACHE PATH "Local checkout of lieff/minih264")
file(SHA256 "${MINIH264_DIR}/minih264e.h" header_hash)
if(NOT header_hash STREQUAL "2e1741fd7eebd067d44410d089f7616f7283766fe79304d202a6ee94a4f7d365")
    message(FATAL_ERROR "Expected minih264e.h from 5d2b0058143ae225a7eb9664bba1f7324ab4a098")
endif()

# Test a candidate fix without changing the checkout or the baseline build.
option(GUARD_CHROMA_EDGES "Keep missing neighbours null during chroma prediction" OFF)
if(GUARD_CHROMA_EDGES)
    file(READ "${MINIH264_DIR}/minih264e.h" source)
    foreach(side left top)
        string(REPLACE "${side} += 8;" "if (${side}) ${side} += 8;" source "${source}")
    endforeach()
    string(REPLACE "left + 16, top + 16," "left ? left + 16 : NULL, top ? top + 16 : NULL,"
           source "${source}")
    string(REPLACE "left + 4, top + 4" "left ? left + 4 : NULL, top ? top + 4 : NULL"
           source "${source}")
    string(REGEX REPLACE "#define IS_NULL[(]p[)] [^\n]+" "#define IS_NULL(p) ((p) == NULL)"
           source "${source}")
    set(MINIH264_DIR "${CMAKE_CURRENT_BINARY_DIR}/guarded")
    file(WRITE "${MINIH264_DIR}/minih264e.h" "${source}")
endif()

find_package(Threads REQUIRED)
add_executable(encode encode.cc codec.c)
target_compile_features(encode PRIVATE c_std_11 cxx_std_20)
target_include_directories(encode PRIVATE "${MINIH264_DIR}")
target_compile_definitions(encode PRIVATE H264E_SVC_API=0 H264E_MAX_THREADS=4)
target_link_libraries(encode PRIVATE Threads::Threads)
