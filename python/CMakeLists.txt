pybind11_add_module(_hotfish MODULE
    python.cc
    direct.cc
    pyscene.cc
    canvas.cc
)

target_link_libraries(_hotfish PRIVATE hotfish Python3::Module)

# We want a submodule hotfish._hotfish, so name the extension "_hotfish"
set_target_properties(_hotfish PROPERTIES
    PREFIX ""          # no 'lib' prefix on Unix
    OUTPUT_NAME "_hotfish"
)

if(UNIX AND NOT APPLE)
    set_target_properties(_hotfish PROPERTIES
        BUILD_RPATH "\$ORIGIN"
        INSTALL_RPATH "\$ORIGIN"
    )
endif()

set(python_package "${CMAKE_CURRENT_BINARY_DIR}/hotfish")
foreach(module IN ITEMS __init__.py direct/__init__.py pyscene/__init__.py
                        canvas/__init__.py physics/__init__.py)
    configure_file("hotfish/${module}" "${python_package}/${module}" COPYONLY)
endforeach()
add_custom_command(TARGET _hotfish POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:_hotfish> "${python_package}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:hotfish> "${python_package}"
)

if(HOTFISH_BUILD_TESTS AND BUILD_TESTING)
    set(python_binding_test
        ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/python_bindings.py"
        "${PROJECT_SOURCE_DIR}/samples")
    add_test(NAME python_binding_tests COMMAND ${python_binding_test})
    add_test(NAME python_binding_vulkan_tests COMMAND ${python_binding_test} --vulkan)
    set_tests_properties(python_binding_vulkan_tests PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 30
        FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
endif()

# Optional: still copy into samples for ad-hoc testing
if(HOTFISH_BUILD_SAMPLES)
    add_custom_command(TARGET _hotfish POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_hotfish> ${PROJECT_BINARY_DIR}/samples/
    )
endif()

include(GNUInstallDirs)

# Install the extension and package files into a 'hotfish' package directory
install(
    TARGETS _hotfish
    LIBRARY DESTINATION hotfish
    RUNTIME DESTINATION hotfish
    ARCHIVE DESTINATION hotfish
)

install(
    DIRECTORY hotfish/
    DESTINATION hotfish
    FILES_MATCHING PATTERN "*.py"
)

install(
    FILES $<TARGET_FILE:hotfish>
    DESTINATION hotfish
)
