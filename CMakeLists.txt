cmake_minimum_required(VERSION 3.11...3.26)

if(${CMAKE_VERSION} VERSION_LESS 3.12)
    cmake_policy(VERSION ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION})
endif()

project(hotfish VERSION 0.1.0 LANGUAGES CXX C)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
else()
    message(STATUS "No CUDA compiler detected, will not build CUDA samples")
endif()

include(CTest)
enable_testing()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

find_package(Python ${TARGET_PYTHON_VERSION} COMPONENTS Interpreter Development)
find_package(Vulkan REQUIRED)
find_package(CUDAToolkit)
find_package(Doxygen COMPONENTS doxygen dot dia)

# Assuming a system-wide install of glslang and SPIRV-Tools. If you really
# want to build them from source change the imports below.
find_package(glslang REQUIRED)
if(NOT SPIRV-Tools)
    add_library(SPIRV-Tools ALIAS SPIRV-Tools-static)
endif()

# # have to do some patchy stuff to work around some sketchy stuff in shaderc
# # get_target_property(GLSL_Include_Base glslang::glslang INTERFACE_INCLUDE_DIRECTORIES)
# # target_include_directories(glslang::glslang INTERFACE "${GLSL_Include_Base}/glslang")
# set(spirv-tools_SOURCE_DIR "${PROJECT_SOURCE_DIR}/extern/shaderc")  # for the build-version.inc updater
# set(glslang_SOURCE_DIR "${PROJECT_SOURCE_DIR}/extern/shaderc")
# # End glslang and SPIRV imports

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
add_subdirectory(extern/glfw3)

# set(SHADERC_SKIP_TESTS ON CACHE BOOL "" FORCE)
# set(SHADERC_SKIP_EXAMPLES ON CACHE BOOL "" FORCE)
# set(SHADERC_SKIP_INSTALL ON CACHE BOOL "" FORCE)
# add_subdirectory(extern/shaderc)
# target_include_directories(shaderc_util PUBLIC "${glslang_INCLUDE_DIRS}/glslang")

add_subdirectory(extern/glm)
add_subdirectory(extern/VulkanMemoryAllocator)
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(VulkanMemoryAllocator INTERFACE -Wno-nullability-completeness)
endif()
if(Python_FOUND)
    add_subdirectory(extern/pybind11)
endif()

add_subdirectory(hotfish)
add_subdirectory(samples)
add_subdirectory(tests)
if(Doxygen_FOUND)
    add_subdirectory(doc)
endif()


set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)
