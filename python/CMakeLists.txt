find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

pybind11_add_module(_hotfish MODULE
    python.cc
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