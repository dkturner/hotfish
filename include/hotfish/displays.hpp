// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hotfish/hotfish.hpp>

namespace hotfish {

struct WindowDisplay {
    std::uintptr_t id; ///< Opaque handle for this connection, valid while the display is attached.
    std::string name;
    Size2D resolution;
    bool current;
};

/// Enumerate connected displays on the window thread. A Wayland compositor owns
/// windowed placement, so no display is marked current for a windowed surface there.
HOTFISH_PUBLIC std::vector<WindowDisplay> windowDisplays(Window& window);

/// Move the existing window between frames. On Wayland an explicit display
/// selection requires fullscreen. Returns false if the display is gone or the move fails.
HOTFISH_PUBLIC bool moveToDisplay(Window& window, std::uintptr_t id);

}
