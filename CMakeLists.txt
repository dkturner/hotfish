# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

set(HOTFISH_RELEASE_VERSION "1.4.0rc1")
string(REGEX MATCH "^[0-9]+[.][0-9]+[.][0-9]+" HOTFISH_NUMERIC_VERSION "${HOTFISH_RELEASE_VERSION}")
project(hotfish VERSION ${HOTFISH_NUMERIC_VERSION} LANGUAGES CXX C)
if(APPLE)
    enable_language(OBJC OBJCXX)
endif()
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
if(MINGW)
    # Prefer the static GCC, C++ standard library, and winpthreads runtimes.
    # Explicit import libraries such as Vulkan and CPython still link dynamically.
    add_link_options(-static)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_LINKER_TYPE)
        get_filename_component(hotfish_compiler_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        find_program(HOTFISH_LLD NAMES ld.lld HINTS "${hotfish_compiler_bin}")
        if(HOTFISH_LLD)
            # GNU ld reports size differences between equivalent Clang and GCC
            # COFF RTTI sections when it links the static libstdc++ archives.
            add_link_options("--ld-path=${HOTFISH_LLD}")
        endif()
    endif()
endif()

option(HOTFISH_BUILD_SAMPLES "Build sample applications" ON)
option(HOTFISH_BUILD_TESTS   "Build tests"               ON)
option(HOTFISH_BUILD_DOC     "Build documentation"       ON)
option(HOTFISH_BUILD_PYTHON  "Build Python bindings"     ON)
set(HOTFISH_ENABLE_CUDA AUTO CACHE STRING "CUDA support (AUTO, ON, or OFF)")
set_property(CACHE HOTFISH_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)

set(HOTFISH_BUILD_CUDA_INTEROP OFF)
set(HOTFISH_BUILD_CUDA_INTEROP_SAMPLE OFF)
if(HOTFISH_ENABLE_CUDA AND NOT MINGW AND
   (NOT HOTFISH_ENABLE_CUDA STREQUAL "AUTO" OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    if(HOTFISH_ENABLE_CUDA STREQUAL "AUTO")
        find_package(CUDAToolkit QUIET)
    else()
        find_package(CUDAToolkit REQUIRED)
    endif()

    if(CUDAToolkit_FOUND AND TARGET CUDA::cudart_static)
        set(HOTFISH_BUILD_CUDA_INTEROP ON)
        if(HOTFISH_BUILD_SAMPLES AND
           (CUDAToolkit_NVCC_EXECUTABLE OR CMAKE_CUDA_COMPILER OR DEFINED ENV{CUDACXX}))
            include(CheckLanguage)
            check_language(CUDA)
            if(CMAKE_CUDA_COMPILER)
                enable_language(CUDA)
                set(HOTFISH_BUILD_CUDA_INTEROP_SAMPLE ON)
            endif()
        endif()
    elseif(HOTFISH_ENABLE_CUDA STREQUAL "AUTO")
        message(STATUS "CUDA toolkit with a static runtime not found. Building without CUDA support.")
    else()
        message(FATAL_ERROR "HOTFISH_ENABLE_CUDA requires CUDA::cudart_static.")
    endif()
endif()

include(GNUInstallDirs)
include(CTest)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

find_package(Vulkan REQUIRED COMPONENTS glslc)
find_package(Threads REQUIRED)
find_package(Doxygen QUIET OPTIONAL_COMPONENTS dot dia)

# Assuming a system-wide install of glslang and SPIRV-Tools. If you really
# want to build them from source change the imports below.
find_package(glslang REQUIRED)

# download submodules
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
    option(GIT_SUBMODULE "Check submodules during build" OFF)
    if(GIT_SUBMODULE)
        message(STATUS "Submodule update")
        execute_process(COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        RESULT_VARIABLE GIT_SUBMOD_RESULT)
        if(NOT GIT_SUBMOD_RESULT EQUAL "0")
            message(FATAL_ERROR "git submodule update --init failed with ${GIT_SUBMOD_RESULT}")
        endif()
    endif()
endif()

find_package(nlohmann_json 3.11 CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
    FetchContent_MakeAvailable(json)
endif()

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
# Migrate the old GLFW 3.3 cache option. Fresh Linux builds include both backends.
if(DEFINED GLFW_USE_WAYLAND)
    if(GLFW_USE_WAYLAND AND NOT DEFINED GLFW_BUILD_X11)
        set(GLFW_BUILD_X11 OFF CACHE BOOL "Build GLFW's X11 backend")
    endif()
    unset(GLFW_USE_WAYLAND CACHE)
endif()
add_subdirectory(extern/glfw3)

add_subdirectory(extern/glm)
add_subdirectory(extern/VulkanMemoryAllocator)
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(VulkanMemoryAllocator INTERFACE -Wno-nullability-completeness)
endif()

include(FetchContent)
function(hotfish_add_manifold)
    set(BUILD_SHARED_LIBS OFF)
    set(MANIFOLD_CROSS_SECTION OFF)
    set(MANIFOLD_DOWNLOADS OFF)
    set(MANIFOLD_TEST OFF)
    FetchContent_Declare(manifold
        URL https://codeload.github.com/elalish/manifold/tar.gz/refs/tags/v3.2.1
        URL_HASH SHA256=c2fddb0f4b2289caff660b29677883f0324415a9901f8f2aed4c83851f994c13
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(manifold)
endfunction()
hotfish_add_manifold()

function(hotfish_add_zstd)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CMAKE_C_VISIBILITY_PRESET hidden)
    set(ZSTD_BUILD_SHARED OFF)
    set(ZSTD_BUILD_STATIC ON)
    set(ZSTD_BUILD_PROGRAMS OFF)
    set(ZSTD_BUILD_TESTS OFF)
    set(ZSTD_BUILD_COMPRESSION OFF)
    set(ZSTD_BUILD_DICTBUILDER OFF)
    set(ZSTD_BUILD_DEPRECATED OFF)
    set(ZSTD_LEGACY_SUPPORT OFF)
    set(ZSTD_MULTITHREAD_SUPPORT OFF)
    FetchContent_Declare(zstd
        URL https://codeload.github.com/facebook/zstd/tar.gz/refs/tags/v1.5.7
        URL_HASH SHA256=37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR build/cmake)
    FetchContent_MakeAvailable(zstd)
    set_property(DIRECTORY "${zstd_SOURCE_DIR}/build/cmake" PROPERTY EXCLUDE_FROM_ALL TRUE)
    if(NOT WIN32 AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_definitions(libzstd_static PRIVATE
            "ZSTDLIB_VISIBLE=__attribute__((visibility(\"hidden\")))"
            "ZSTDERRORLIB_VISIBLE=__attribute__((visibility(\"hidden\")))")
    endif()
endfunction()
hotfish_add_zstd()
FetchContent_GetProperties(zstd)

add_subdirectory(hotfish)
if(HOTFISH_BUILD_SAMPLES)
    add_subdirectory(samples)
endif()
if(HOTFISH_BUILD_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()
if(HOTFISH_BUILD_DOC AND Doxygen_FOUND)
    add_subdirectory(doc)
endif()
if(HOTFISH_BUILD_PYTHON)
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    set(PYBIND11_FINDPYTHON ON CACHE BOOL "Use FindPython3 for pybind11" FORCE)
    add_subdirectory(extern/pybind11)
    add_subdirectory(python)
endif()


set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${HOTFISH_RELEASE_VERSION})
set(CPACK_PACKAGE_NAME ${PROJECT_NAME}-sdk)
set(CPACK_PACKAGE_VERSION ${HOTFISH_RELEASE_VERSION})
set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-${HOTFISH_RELEASE_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_COMPONENTS_ALL sdk)
set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)
set(CPACK_COMPONENTS_GROUPING ALL_COMPONENTS_IN_ONE)
set(CPACK_COMPONENT_INCLUDE_TOPLEVEL_DIRECTORY ON)
if(WIN32)
    set(CPACK_GENERATOR ZIP)
endif()
include(CPack)
