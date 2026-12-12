# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

if(WIN32)
  if(NOT MINGW)
    message(FATAL_ERROR "Build environment not supported - maybe update cmake/Findglslang.cmake?")
  endif()
  set(sys_include_path "$ENV{PKG_CONFIG_SYSTEM_INCLUDE_PATH}")
  set(sys_library_path "$ENV{PKG_CONFIG_SYSTEM_LIBRARY_PATH}")
elseif(DEFINED ENV{VULKAN_SDK})
  set(sys_include_path "$ENV{VULKAN_SDK}/include")
  set(sys_library_path "$ENV{VULKAN_SDK}/lib")
endif()

find_path(glslang_INCLUDE_DIR NAMES glslang/build_info.h HINTS "${sys_include_path}")

# Recent glslang releases fold the auxiliary archives into libglslang.
# Older releases still need the separate archives when they are present.
set(glslang_components glslang SPIRV MachineIndependent OSDependent GenericCodeGen
                       SPIRV-Tools-opt SPIRV-Tools)
foreach(component IN LISTS glslang_components)
  if(MINGW)
    # Shared libraries import the GCC runtime, which the MinGW SDK links statically.
    set(library_name "lib${component}.a")
  else()
    set(library_name "${component}")
  endif()
  find_library(${component}_LIBRARY NAMES "${library_name}" HINTS "${sys_library_path}")
  mark_as_advanced(${component}_LIBRARY)
endforeach()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(glslang
  REQUIRED_VARS glslang_INCLUDE_DIR glslang_LIBRARY SPIRV-Tools-opt_LIBRARY SPIRV-Tools_LIBRARY)
mark_as_advanced(glslang_INCLUDE_DIR)

if(glslang_FOUND AND NOT TARGET glslang)
  add_library(glslang UNKNOWN IMPORTED)
  set_target_properties(glslang PROPERTIES
    IMPORTED_LOCATION "${glslang_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${glslang_INCLUDE_DIR}")
  foreach(component IN ITEMS SPIRV MachineIndependent OSDependent GenericCodeGen
                             SPIRV-Tools-opt SPIRV-Tools)
    if(${component}_LIBRARY)
      target_link_libraries(glslang INTERFACE "${${component}_LIBRARY}")
    endif()
  endforeach()

  target_link_libraries(glslang INTERFACE Threads::Threads)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_library(LIBRT rt)
    if(LIBRT)
      target_link_libraries(glslang INTERFACE "${LIBRT}")
    endif()
  endif()
endif()
