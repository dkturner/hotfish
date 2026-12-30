# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

if(links MATCHES "(^|;)glm(::[^;]+)?(;|$)")
    message(FATAL_ERROR "Use hotfish::linalg in the Python extension. GLM is private to the library.")
endif()
file(GLOB sources "${CMAKE_CURRENT_LIST_DIR}/*.cc" "${CMAKE_CURRENT_LIST_DIR}/*.hpp")
foreach(source IN LISTS sources)
    file(STRINGS "${source}" matches REGEX "(#[ \t]*include[ \t]*[<\"]glm/|glm[ \t]*::)")
    if(matches)
        message(FATAL_ERROR "${source} uses GLM directly. Expose the operation in hotfish::linalg first.")
    endif()
endforeach()
