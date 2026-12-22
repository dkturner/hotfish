// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#include "platform_file_drag.hpp"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <stdexcept>

namespace hotfish::platform {

#ifdef HOTFISH_DRAG_X11
std::unique_ptr<FileDrag> createX11FileDrag(GLFWwindow*);
#endif
#ifdef HOTFISH_DRAG_WAYLAND
GLFWAPI FileDrag* createWaylandFileDrag(GLFWwindow*);
#endif

std::unique_ptr<FileDrag> createFileDrag(GLFWwindow* window) {
    switch (glfwGetPlatform()) {
#ifdef HOTFISH_DRAG_WAYLAND
    case GLFW_PLATFORM_WAYLAND: return std::unique_ptr<FileDrag>(createWaylandFileDrag(window));
#endif
#ifdef HOTFISH_DRAG_X11
    case GLFW_PLATFORM_X11: return createX11FileDrag(window);
#endif
    default: throw std::runtime_error("unsupported GLFW file drag platform");
    }
}

}
