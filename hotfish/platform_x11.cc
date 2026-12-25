// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#include "platform_file_uri.hpp"
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <xcb/xcb.h>
#include <X11/cursorfont.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace hotfish::platform {
namespace {
template<class T> auto reply(T* value) {
    return std::unique_ptr<T, decltype(&std::free)>(value, &std::free);
}

// Xlib and the Vulkan X11 driver share libxcb's extension registry. A direct
// link here lets wheel repair bundle a second copy in the same process.
class XcbApi {
    std::unique_ptr<void, int (*)(void*)> library{dlopen("libxcb.so.1", RTLD_NOW | RTLD_LOCAL), dlclose};

    template<class T> T load(const char* name) const {
        if (!library) throw std::runtime_error("unable to load libxcb.so.1");
        auto address = dlsym(library.get(), name);
        if (!address) throw std::runtime_error(std::string("missing XCB function: ") + name);
        return reinterpret_cast<T>(address);
    }
public:
#define HOTFISH_XCB_FUNCTION(name) decltype(&::xcb_##name) name = load<decltype(name)>("xcb_" #name)
    HOTFISH_XCB_FUNCTION(change_property);
    HOTFISH_XCB_FUNCTION(connect);
    HOTFISH_XCB_FUNCTION(connection_has_error);
    HOTFISH_XCB_FUNCTION(create_window);
    HOTFISH_XCB_FUNCTION(destroy_window);
    HOTFISH_XCB_FUNCTION(disconnect);
    HOTFISH_XCB_FUNCTION(flush);
    HOTFISH_XCB_FUNCTION(generate_id);
    HOTFISH_XCB_FUNCTION(get_maximum_request_length);
    HOTFISH_XCB_FUNCTION(get_property);
    HOTFISH_XCB_FUNCTION(get_property_reply);
    HOTFISH_XCB_FUNCTION(get_property_value);
    HOTFISH_XCB_FUNCTION(get_selection_owner);
    HOTFISH_XCB_FUNCTION(get_selection_owner_reply);
    HOTFISH_XCB_FUNCTION(intern_atom);
    HOTFISH_XCB_FUNCTION(intern_atom_reply);
    HOTFISH_XCB_FUNCTION(poll_for_event);
    HOTFISH_XCB_FUNCTION(query_tree);
    HOTFISH_XCB_FUNCTION(query_tree_reply);
    HOTFISH_XCB_FUNCTION(send_event);
    HOTFISH_XCB_FUNCTION(set_selection_owner);
    HOTFISH_XCB_FUNCTION(translate_coordinates);
    HOTFISH_XCB_FUNCTION(translate_coordinates_reply);
#undef HOTFISH_XCB_FUNCTION
};

struct Target {
    xcb_window_t window{}, receiver{};
    uint32_t version{};
};

class X11FileDrag final : public FileDrag {
    using Clock = std::chrono::steady_clock;
    enum Atom { aware, proxy, enter, position, status, leave, drop, finished, copy,
                selection, targets, uriList, actionList, atomCount };
    static constexpr const char* names[] = {
        "XdndAware", "XdndProxy", "XdndEnter", "XdndPosition", "XdndStatus", "XdndLeave",
        "XdndDrop", "XdndFinished", "XdndActionCopy", "XdndSelection", "TARGETS", "text/uri-list", "XdndActionList"
    };
    std::optional<XcbApi> xcb;
    xcb_connection_t* connection = nullptr;
    GLFWwindow* window;
    Display* display;
    Cursor copyCursor{}, rejectCursor{};
    xcb_window_t origin{}, root{}, source{};
    std::array<xcb_atom_t, atomCount> atoms{};
    Target target{};
    std::string uris;
    uint32_t coordinates{};
    xcb_timestamp_t timestamp{};
    bool waiting = false, changed = false, accepted = false, released = false, dropped = false;
    Clock::time_point deadline;

    bool connect() {
        if (connection) return !xcb->connection_has_error(connection);
        // Use an independent event queue so GLFW cannot consume our selection
        // requests or XdndStatus replies. GLFW keeps its implicit pointer grab.
        xcb.emplace();
        connection = xcb->connect(DisplayString(display), nullptr);
        if (!connection || xcb->connection_has_error(connection)) return false;
        origin = glfwGetX11Window(window);
        auto tree = reply(xcb->query_tree_reply(connection, xcb->query_tree(connection, origin), nullptr));
        if (!tree) return false;
        root = tree->root;
        std::array<xcb_intern_atom_cookie_t, atomCount> cookies;
        for (size_t i = 0; i < atomCount; ++i)
            cookies[i] = xcb->intern_atom(connection, 0, std::strlen(names[i]), names[i]);
        for (size_t i = 0; i < atomCount; ++i) {
            auto atom = reply(xcb->intern_atom_reply(connection, cookies[i], nullptr));
            if (!atom) return false;
            atoms[i] = atom->atom;
        }
        return true;
    }
    uint32_t property(xcb_window_t id, Atom name, xcb_atom_t type) {
        auto value = reply(xcb->get_property_reply(connection,
            xcb->get_property(connection, false, id, atoms[name], type, 0, 1), nullptr));
        if (!value || value->type != type || value->format != 32 || value->value_len != 1) return 0;
        return *static_cast<const uint32_t*>(xcb->get_property_value(value.get()));
    }
    Target findTarget(int16_t x, int16_t y) {
        auto at = reply(xcb->translate_coordinates_reply(connection,
            xcb->translate_coordinates(connection, root, root, x, y), nullptr));
        if (!at || !at->same_screen) return {};
        // Probe the desktop root only when the pointer is on the desktop.
        // Some file managers register an XdndProxy on the root itself.
        auto id = at->child ? at->child : root;
        while (id) {
            auto receiver = property(id, proxy, XCB_ATOM_WINDOW);
            if (!receiver || property(receiver, proxy, XCB_ATOM_WINDOW) != receiver) receiver = id;
            auto version = property(receiver, aware, XCB_ATOM_ATOM);
            if (version >= 3) return {id, receiver, std::min(version, 5u)};
            if (id == root) break;
            at = reply(xcb->translate_coordinates_reply(connection,
                xcb->translate_coordinates(connection, root, id, x, y), nullptr));
            if (!at || !at->same_screen) break;
            id = at->child;
        }
        return {};
    }
    void message(Atom type, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0) {
        xcb_client_message_event_t event{};
        event.response_type = XCB_CLIENT_MESSAGE;
        event.format = 32;
        event.window = target.window;
        event.type = atoms[type];
        event.data.data32[0] = source;
        event.data.data32[1] = a;
        event.data.data32[2] = b;
        event.data.data32[3] = c;
        event.data.data32[4] = d;
        xcb->send_event(connection, false, target.receiver, 0, reinterpret_cast<const char*>(&event));
    }
    void feedback(bool available) {
        Cursor& cursor = available ? copyCursor : rejectCursor;
        if (!cursor) cursor = XCreateFontCursor(display, available ? XC_plus : XC_X_cursor);
        XChangeActivePointerGrab(display, ButtonPressMask | ButtonReleaseMask | PointerMotionMask,
                                 cursor, CurrentTime);
        XFlush(display);
    }
    void progress() {
        if (!target.window || waiting || dropped || !timestamp) return;
        if (changed) {
            message(position, 0, coordinates, timestamp, atoms[copy]);
            changed = false;
            waiting = true;
        } else if (released) {
            if (!accepted) { abandon(); return; }
            message(drop, 0, timestamp);
            dropped = true;
            deadline = Clock::now() + std::chrono::seconds(30);
        }
        xcb->flush(connection);
    }
    void end() {
        if (!source) return;
        xcb->destroy_window(connection, source);
        xcb->flush(connection);
        source = 0;
        target = {};
        timestamp = 0;
        waiting = changed = accepted = released = dropped = false;
        uris.clear();
    }
    void abandon() {
        if (source && target.window && !dropped) message(leave);
        end();
    }
    void serve(const xcb_selection_request_event_t& request) {
        xcb_selection_notify_event_t answer{};
        answer.response_type = XCB_SELECTION_NOTIFY;
        answer.requestor = request.requestor;
        answer.selection = request.selection;
        answer.target = request.target;
        answer.time = request.time;
        auto dest = request.property ? request.property : request.target;
        if (request.target == atoms[uriList]) {
            xcb->change_property(connection, XCB_PROP_MODE_REPLACE, request.requestor, dest,
                                atoms[uriList], 8, uris.size(), uris.data());
            answer.property = dest;
        } else if (request.target == atoms[targets]) {
            const xcb_atom_t types[] = {atoms[targets], atoms[uriList]};
            xcb->change_property(connection, XCB_PROP_MODE_REPLACE, request.requestor, dest,
                                XCB_ATOM_ATOM, 32, 2, types);
            answer.property = dest;
        }
        xcb->send_event(connection, false, request.requestor, 0, reinterpret_cast<const char*>(&answer));
        xcb->flush(connection);
    }
public:
    explicit X11FileDrag(GLFWwindow* window) : window(window), display(glfwGetX11Display()) {}
    ~X11FileDrag() override {
        abandon();
        if (copyCursor) XFreeCursor(display, copyCursor);
        if (rejectCursor) XFreeCursor(display, rejectCursor);
        if (connection) xcb->disconnect(connection);
    }
    bool begin(std::span<const std::filesystem::path> paths, double x, double y) override {
        if (source || !connect() || !root) return false;
        uris = fileUriList(paths);
        if (uris.size() > uint64_t(xcb->get_maximum_request_length(connection)) * 4 - 32)
            throw std::length_error("file list exceeds the X server's maximum property size");
        source = xcb->generate_id(connection);
        const uint32_t events = XCB_EVENT_MASK_PROPERTY_CHANGE;
        xcb->create_window(connection, XCB_COPY_FROM_PARENT, source, root, 0, 0, 1, 1, 0,
                          XCB_WINDOW_CLASS_INPUT_OUTPUT, XCB_COPY_FROM_PARENT, XCB_CW_EVENT_MASK, &events);
        // PropertyNotify supplies a server timestamp for the XDND exchange.
        xcb->change_property(connection, XCB_PROP_MODE_REPLACE, source, atoms[actionList],
                            XCB_ATOM_ATOM, 32, 1, &atoms[copy]);
        xcb->set_selection_owner(connection, source, atoms[selection], XCB_CURRENT_TIME);
        auto owner = reply(xcb->get_selection_owner_reply(connection,
            xcb->get_selection_owner(connection, atoms[selection]), nullptr));
        if (!owner || owner->owner != source) { end(); return false; }
        feedback(false);
        move(x, y);
        return true;
    }
    void move(double x, double y) override {
        if (!source || released) return;
        auto at = reply(xcb->translate_coordinates_reply(connection, xcb->translate_coordinates(
            connection, origin, root, static_cast<int16_t>(x), static_cast<int16_t>(y)), nullptr));
        if (!at) { cancel(); return; }
        auto next = findTarget(at->dst_x, at->dst_y);
        if (target.window != next.window || target.receiver != next.receiver) {
            if (target.window) message(leave);
            if (accepted) feedback(false);
            target = next;
            waiting = accepted = false;
            if (target.window) message(enter, target.version << 24, atoms[uriList]);
            xcb->flush(connection);
        }
        coordinates = (uint32_t(uint16_t(at->dst_x)) << 16) | uint16_t(at->dst_y);
        changed = true;
        progress();
    }
    void release() override {
        if (!source || released) return;
        if (!target.window) { cancel(); return; }
        released = true;
        deadline = Clock::now() + std::chrono::seconds(5);
        progress();
    }
    void cancel() override {
        // A target may take keyboard focus as it accepts the drop. Continue
        // serving the selection after release until it sends XdndFinished.
        if (!released) abandon();
    }
    void poll() override {
        if (!connection) return;
        while (auto event = reply(xcb->poll_for_event(connection))) {
            if (!source) continue;
            switch (event->response_type & 127) {
            case XCB_PROPERTY_NOTIFY: {
                auto& p = reinterpret_cast<xcb_property_notify_event_t&>(*event);
                if (p.window == source && p.atom == atoms[actionList]) { timestamp = p.time; progress(); }
                break;
            }
            case XCB_CLIENT_MESSAGE: {
                auto& m = reinterpret_cast<xcb_client_message_event_t&>(*event);
                if (m.window != source || m.format != 32 || m.data.data32[0] != target.window) break;
                if (m.type == atoms[status] && waiting) {
                    bool canCopy = (m.data.data32[1] & 1) && m.data.data32[4] == atoms[copy];
                    if (!released && accepted != canCopy) feedback(canCopy);
                    accepted = canCopy;
                    waiting = false;
                    progress();
                } else if (m.type == atoms[finished] && dropped) end();
                break;
            }
            case XCB_SELECTION_REQUEST: {
                auto& r = reinterpret_cast<xcb_selection_request_event_t&>(*event);
                if (r.owner == source && r.selection == atoms[selection]) serve(r);
                break;
            }
            case XCB_SELECTION_CLEAR:
                if (reinterpret_cast<xcb_selection_clear_event_t&>(*event).owner == source) abandon();
                break;
            }
        }
        if (source && released && Clock::now() >= deadline) abandon();
    }
};
}
std::unique_ptr<FileDrag> createX11FileDrag(GLFWwindow* window) {
    return std::make_unique<X11FileDrag>(window);
}
}
