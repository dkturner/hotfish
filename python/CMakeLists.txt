# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

set(python_binding_sources
    python.cc
    direct.cc
    linalg.cc
    pyscene.cc
    shadergraph.cc
    shader_kernel.cc
    canvas.cc
    geometry.cc
    spline.cc
    tensor.cc
    physics.cc
    solid.cc
    surface.cc
    particles.cc
    robot.cc
    vertex.cc
    fabric.cc
)
if(MINGW)
    # pybind11's post-link strip can fail on MinGW PE/COFF binaries.
    set(python_binding_options NO_EXTRAS)
endif()
pybind11_add_module(_hotfish MODULE ${python_binding_options} ${python_binding_sources})
target_include_directories(_hotfish PRIVATE "${PROJECT_SOURCE_DIR}/extern/dlpack/include")

set(python_docstrings_fallback "${CMAKE_CURRENT_SOURCE_DIR}/generated")
set(python_docstrings_header "hotfish_python_docstrings.hpp")
if(Doxygen_FOUND)
    set(python_docstrings_dir "${CMAKE_CURRENT_BINARY_DIR}/docstrings")
    set(doxyfile "${python_docstrings_dir}/Doxyfile")
    set(generated_docstrings "${python_docstrings_dir}/${python_docstrings_header}")
    set(docstrings_script "${CMAKE_CURRENT_SOURCE_DIR}/generate_docstrings.py")
    configure_file(Doxyfile.docstrings.in "${doxyfile}" @ONLY)
    file(GLOB_RECURSE python_documented_headers CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/include/hotfish/*.h"
        "${PROJECT_SOURCE_DIR}/include/hotfish/*.hpp")
    add_custom_command(OUTPUT "${generated_docstrings}"
        COMMAND Doxygen::doxygen "${doxyfile}"
        COMMAND Python3::Interpreter "${docstrings_script}"
                "${python_docstrings_dir}/xml" "${generated_docstrings}" ${python_binding_sources}
        DEPENDS "${doxyfile}" "${docstrings_script}" ${python_documented_headers}
                ${python_binding_sources}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Generating Python docstrings from Doxygen XML"
        VERBATIM)
    add_custom_target(update-python-docstrings
        COMMAND ${CMAKE_COMMAND} -E make_directory "${python_docstrings_fallback}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${generated_docstrings}"
                "${python_docstrings_fallback}/${python_docstrings_header}"
        DEPENDS "${generated_docstrings}"
        VERBATIM)
    add_dependencies(_hotfish update-python-docstrings)
else()
    set(python_docstrings_dir "${python_docstrings_fallback}")
endif()
target_include_directories(_hotfish PRIVATE "${python_docstrings_dir}")

target_link_libraries(_hotfish PRIVATE hotfish Python3::Module)

# Check every binding build, including incremental builds without a new configure.
add_custom_target(check_binding_dependencies
    COMMAND "${CMAKE_COMMAND}" "-Dlinks=$<TARGET_PROPERTY:_hotfish,LINK_LIBRARIES>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_dependencies.cmake"
    VERBATIM)
add_dependencies(_hotfish check_binding_dependencies)

# We want a submodule hotfish._hotfish, so name the extension "_hotfish"
set_target_properties(_hotfish PROPERTIES
    PREFIX ""          # no 'lib' prefix on Unix
    OUTPUT_NAME "_hotfish"
)

if(APPLE)
    set_target_properties(_hotfish PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    set_target_properties(_hotfish PROPERTIES
        BUILD_RPATH "\$ORIGIN"
        INSTALL_RPATH "\$ORIGIN"
    )
endif()

set(hotfish_python_library_name "$<TARGET_FILE_NAME:hotfish>")
if(UNIX)
    set(hotfish_python_library_name "$<TARGET_SONAME_FILE_NAME:hotfish>")
endif()

set(python_package "${CMAKE_CURRENT_BINARY_DIR}/hotfish")
foreach(module IN ITEMS __init__.py direct/__init__.py pyscene/__init__.py pyscene/_webcam.py pyscene/_shader.py
                        canvas/__init__.py tensor/__init__.py tensor/_autodiff.py tensor/_memory.py tensor/_rollout.py tensor/_transfer.py tensor/_graph.py tensor/_stream_vjp.py
                        linalg/__init__.py geom/__init__.py
                        physics/__init__.py physics/_particles.py)
    configure_file("hotfish/${module}" "${python_package}/${module}" COPYONLY)
endforeach()
add_custom_command(TARGET _hotfish POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:_hotfish> "${python_package}"
)

# The runtime library can change without forcing the extension to relink.
add_custom_target(stage_hotfish_python_library
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:hotfish>
            "${python_package}/${hotfish_python_library_name}"
    DEPENDS hotfish
    VERBATIM)
add_dependencies(_hotfish stage_hotfish_python_library)

# Wheel builds install stubgen in the isolated build environment. Also stage
# the stubs for local CMake users who have installed the build dependency.
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import pybind11_stubgen"
    RESULT_VARIABLE stubgen_status ERROR_QUIET)
if(SKBUILD OR stubgen_status EQUAL 0)
    set(stub_script "${CMAKE_CURRENT_SOURCE_DIR}/generate_stubs.py")
    if(MINGW)
        get_filename_component(stub_dll_directory "${CMAKE_CXX_COMPILER}" DIRECTORY)
    endif()
    set(stub_files)
    foreach(module IN ITEMS __init__ canvas direct geom linalg physics pyscene tensor)
        list(APPEND stub_files "${python_package}/_hotfish/${module}.pyi")
    endforeach()
    set_property(TARGET _hotfish APPEND PROPERTY LINK_DEPENDS "${stub_script}")
    add_custom_command(TARGET _hotfish POST_BUILD
        COMMAND Python3::Interpreter -B "${stub_script}" "${CMAKE_CURRENT_BINARY_DIR}" ${stub_dll_directory}
        COMMAND ${CMAKE_COMMAND} -E touch "${python_package}/py.typed"
        BYPRODUCTS ${stub_files} "${python_package}/py.typed"
        COMMENT "Generating Python typing stubs from the staged Hotfish extension"
        VERBATIM)
    install(FILES ${stub_files} DESTINATION hotfish/_hotfish COMPONENT python)
    install(FILES "${python_package}/py.typed" DESTINATION hotfish COMPONENT python)
else()
    message(STATUS "Python stubs disabled (install pybind11-stubgen to enable them)")
endif()

if(HOTFISH_BUILD_TESTS AND BUILD_TESTING)
    set(python_binding_test
        ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/python_bindings.py"
        "${PROJECT_SOURCE_DIR}/samples")
    add_test(NAME soft_body_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/soft_bodies.py")
    add_test(NAME spline_tests COMMAND ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/splines.py")
    set_tests_properties(spline_tests PROPERTIES ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:${CMAKE_CURRENT_BINARY_DIR}")
    if(APPLE)
        # Allow the same time for MoltenVK pipeline compilation as in the wheel checks.
        set_tests_properties(spline_tests PROPERTIES TIMEOUT 3600)
    endif()
    set_tests_properties(soft_body_tests spline_tests PROPERTIES SKIP_RETURN_CODE 77
        FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
    add_test(NAME video_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/video.py")
    add_test(NAME visibility_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/visibility.py")
    add_test(NAME visibility_sample_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/visibility.py" --validation)
    add_test(NAME indirect_draw_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/indirect_draws.py" --validation)
    add_test(NAME render_profile_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/render_profile.py"
        --validation --frames 3 --size 128)
    add_test(NAME blender_material_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/blender_materials.py")
    add_test(NAME gltf_material_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/gltf_materials.py" --validation)
    add_test(NAME fragment_graph_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/fragment_graph.py")
    add_test(NAME shadow_quality_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/shadow_quality.py")
    add_test(NAME shadow_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/shadows.py" --check --validation)
    add_test(NAME hdr_environment_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/hdr_environment.py" --check --validation)
    add_test(NAME postprocessing_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/postprocessing.py")
    add_test(NAME image_operations_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/image_operations.py")
    add_test(NAME sensor_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/sensors.py")
    add_test(NAME sensor_sample_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
        ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/sensors.py" --validation --samples 4)
    set_tests_properties(fragment_graph_tests image_operations_tests visibility_tests visibility_sample_tests sensor_tests sensor_sample_tests video_tests indirect_draw_tests render_profile_tests blender_material_tests gltf_material_tests shadow_tests shadow_quality_tests hdr_environment_tests postprocessing_tests
        PROPERTIES SKIP_RETURN_CODE 77
        FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
    add_test(NAME sample_download_tests COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/release_checks.py" samples)
    set_tests_properties(sample_download_tests PROPERTIES ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:${CMAKE_CURRENT_BINARY_DIR}")
    # Native selection and drag tests need an isolated display for synthetic input.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GLFW_BUILD_X11)
        find_program(HOTFISH_XVFB_RUN xvfb-run)
        find_program(HOTFISH_XVFB Xvfb)
        find_program(HOTFISH_XAUTH xauth)
        find_program(HOTFISH_XWININFO xwininfo)
        find_library(HOTFISH_XTST NAMES Xtst libXtst.so.6)
        if(HOTFISH_XVFB_RUN AND HOTFISH_XVFB AND HOTFISH_XAUTH)
            add_test(NAME shadow_window_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
                ${HOTFISH_XVFB_RUN} -a ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/samples/shadows.py" --validation --frames 3)
            set_tests_properties(shadow_window_tests PROPERTIES TIMEOUT 90
                FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
            add_test(NAME window_video_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
                ${HOTFISH_XVFB_RUN} -a ${Python3_EXECUTABLE} -X faulthandler "${PROJECT_SOURCE_DIR}/tests/video.py" --window)
            set_tests_properties(window_video_tests PROPERTIES TIMEOUT 45
                FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
        endif()
        if(HOTFISH_XVFB_RUN AND HOTFISH_XVFB AND HOTFISH_XAUTH AND HOTFISH_XWININFO AND HOTFISH_XTST)
            add_test(NAME window_input_tests COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
                ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/window_input.py" --xvfb)
            set_tests_properties(window_input_tests PROPERTIES TIMEOUT 45
                FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
        endif()
    endif()
    add_test(NAME python_binding_tests COMMAND ${python_binding_test})
    add_test(NAME python_binding_vulkan_tests COMMAND ${python_binding_test} --vulkan)
    set_tests_properties(python_binding_tests PROPERTIES
        FAIL_REGULAR_EXPRESSION "Validation Error|VUID|SYNC-HAZARD")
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

# Install the extension and its runtime library beside the Python modules.
install(
    TARGETS _hotfish
    LIBRARY DESTINATION hotfish COMPONENT python
    RUNTIME DESTINATION hotfish COMPONENT python
)

install(
    DIRECTORY hotfish/
    DESTINATION hotfish
    COMPONENT python
    FILES_MATCHING PATTERN "*.py"
)

install(FILES "$<TARGET_FILE:hotfish>" DESTINATION hotfish
    RENAME "${hotfish_python_library_name}" COMPONENT python)

if(APPLE)
    option(HOTFISH_BUNDLE_MOLTENVK "Include the LunarG SDK's MoltenVK ICD in the Python package" OFF)
    if(HOTFISH_BUNDLE_MOLTENVK)
        find_file(HOTFISH_MOLTENVK_DYLIB NAMES libMoltenVK.dylib
            PATHS "$ENV{VULKAN_SDK}/lib" "$ENV{VULKAN_SDK}/../MoltenVK/dylib/macOS"
            NO_DEFAULT_PATH REQUIRED)
        file(READ "$ENV{VULKAN_SDK}/share/vulkan/icd.d/MoltenVK_icd.json" moltenvk_manifest)
        string(JSON moltenvk_manifest SET "${moltenvk_manifest}" ICD library_path "\"./libMoltenVK.dylib\"")
        set(wheel_manifest "${CMAKE_CURRENT_BINARY_DIR}/MoltenVK_icd.json")
        file(WRITE "${wheel_manifest}" "${moltenvk_manifest}\n")
        file(REAL_PATH "${HOTFISH_MOLTENVK_DYLIB}" moltenvk_dylib)
        install(FILES "${moltenvk_dylib}" DESTINATION hotfish/_vulkan
            RENAME libMoltenVK.dylib COMPONENT python)
        install(FILES "${wheel_manifest}" DESTINATION hotfish/_vulkan COMPONENT python)
    endif()
endif()
