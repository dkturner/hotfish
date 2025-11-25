cmake_minimum_required(VERSION 3.11...3.26)

if(${CMAKE_VERSION} VERSION_LESS 3.12)
    cmake_policy(VERSION ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION})
endif()

project(hotfish VERSION 0.1.0 LANGUAGES CXX C)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

option(HOTFISH_BUILD_SAMPLES "Build sample applications" ON)
option(HOTFISH_BUILD_TESTS   "Build tests"               ON)
option(HOTFISH_BUILD_DOC     "Build documentation"       ON)
option(HOTFISH_BUILD_PYTHON  "Build Python bindings"     ON)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
else()
    message(STATUS "No CUDA compiler detected, will not build CUDA support")
endif()

include(CTest)
enable_testing()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

find_package(Vulkan REQUIRED)
find_package(CUDAToolkit)
find_package(Doxygen COMPONENTS doxygen dot dia)

# Assuming a system-wide install of glslang and SPIRV-Tools. If you really
# want to build them from source change the imports below.
find_package(glslang REQUIRED)
if(NOT SPIRV-Tools)
    add_library(SPIRV-Tools ALIAS SPIRV-Tools-static)
endif()

# download submodules
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
    option(GIT_SUBMODULE "Check submodules during build" ON)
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

include(FetchContent)

FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(json)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(extern/glfw3)

add_subdirectory(extern/glm)
add_subdirectory(extern/VulkanMemoryAllocator)
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(VulkanMemoryAllocator INTERFACE -Wno-nullability-completeness)
endif()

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
    set(PYBIND11_FINDPYTHON ON CACHE BOOL "Use FindPython3 for pybind11" FORCE)
    add_subdirectory(extern/pybind11)
    add_subdirectory(python)
endif()


set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)
