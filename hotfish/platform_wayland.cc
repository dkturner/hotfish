// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "platform_file_uri.hpp"
#include <algorithm>
#include <atomic>
#include <poll.h>
#include <thread>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

// This adapter is built into the pinned GLFW library. Its mouse callback runs
// with the wl_pointer.button serial installed, before later seat events replace it.
extern "C" {
#include "internal.h"
#include "wayland-client-protocol.h"
}

namespace hotfish::platform {
namespace {

// GLFW receives incoming drops by reading a pipe synchronously. Dispatch
// outgoing offers on their own queue so a drop back into Hotfish can finish.
template<class T> void loadClientFunction(T& function, const char* name) {
    function = reinterpret_cast<T>(_glfwPlatformGetModuleSymbol(_glfw.wl.client.handle, name));
}
struct QueueAPI {
    decltype(&wl_display_create_queue) create;
    decltype(&wl_proxy_set_queue) assign;
    decltype(&wl_event_queue_destroy) destroy;
    decltype(&wl_display_prepare_read_queue) prepare;
    decltype(&wl_display_dispatch_queue_pending) dispatch;

    QueueAPI() {
        loadClientFunction(create, "wl_display_create_queue");
        loadClientFunction(assign, "wl_proxy_set_queue");
        loadClientFunction(destroy, "wl_event_queue_destroy");
        loadClientFunction(prepare, "wl_display_prepare_read_queue");
        loadClientFunction(dispatch, "wl_display_dispatch_queue_pending");
    }
};

struct Offer {
    wl_data_source* source = nullptr;
    std::string uris;
    const QueueAPI& api;
    wl_event_queue* queue;
    std::atomic_bool retire{false}, finished{false};
    struct Transfer { int fd; size_t offset; };
    std::list<Transfer> transfers;

    std::jthread worker;

    explicit Offer(const QueueAPI& api) : api(api), queue(api.create(_glfw.wl.display)) {}
    void run(std::stop_token stop) {
        // A receiver may close its pipe early. Mask SIGPIPE on this dedicated
        // thread so write reports EPIPE without changing process signal handlers.
        sigset_t mask;
        sigemptyset(&mask);
        sigaddset(&mask, SIGPIPE);
        if (pthread_sigmask(SIG_BLOCK, &mask, nullptr) != 0) {
            finished = true;
            return;
        }
        auto* display = _glfw.wl.display;
        pollfd socket{wl_display_get_fd(display), POLLIN, 0};
        while (!stop.stop_requested()) {
            if (api.dispatch(display, queue) < 0) break;
            flush();
            if (retire && transfers.empty()) break;
            if (api.prepare(display, queue) != 0) continue;
            // Bound the wait so a closed window or a newly writable transfer
            // pipe is serviced even when the compositor sends no further input.
            if (::poll(&socket, 1, 25) > 0) {
                if (wl_display_read_events(display) < 0) break;
            } else {
                wl_display_cancel_read(display);
            }
        }
        finished = true;
    }
    ~Offer() {
        if (worker.joinable()) {
            worker.request_stop();
            worker.join();
        }
        for (auto& stream : transfers) close(stream.fd);
        if (source) wl_data_source_destroy(source);
        if (queue) api.destroy(queue);
    }
    static void send(void* data, wl_data_source*, const char* mime, int fd) {
        auto& self = *static_cast<Offer*>(data);
        const int flags = fcntl(fd, F_GETFL);
        if (strcmp(mime, "text/uri-list") || flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
            close(fd);
            return;
        }
        self.transfers.push_back({fd, 0});
        self.flush();
    }
    void flush() {
        transfers.remove_if([&](Transfer& stream) {
            while (stream.offset < uris.size()) {
                auto n = write(stream.fd, uris.data() + stream.offset, uris.size() - stream.offset);
                if (n < 0 && errno == EINTR) continue;
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return false;
                if (n <= 0) break;
                stream.offset += n;
            }
            close(stream.fd);
            return true;
        });
    }
    static void finish(void* data, wl_data_source*) { static_cast<Offer*>(data)->retire = true; }
    static constexpr wl_data_source_listener listener{
        [](void*, wl_data_source*, const char*) {}, send, finish,
        [](void*, wl_data_source*) {}, finish, [](void*, wl_data_source*, uint32_t) {}
    };
};

class WaylandFileDrag final : public FileDrag {
public:
    explicit WaylandFileDrag(GLFWwindow* origin) : window(reinterpret_cast<_GLFWwindow*>(origin)) {
        // GLFW binds v1 for clipboard and incoming drops. Bind up to v3 on the
        // same connection to negotiate copy and receive drag completion events.
        auto* registry = wl_display_get_registry(_glfw.wl.display);
        if (!registry) return;
        static constexpr wl_registry_listener globals{
            [](void* data, wl_registry* registry, uint32_t name, const char* interface, uint32_t version) {
                auto& self = *static_cast<WaylandFileDrag*>(data);
                if (!self.manager && strcmp(interface, "wl_data_device_manager") == 0) {
                    self.version = std::min(version, 3u);
                    self.manager = static_cast<wl_data_device_manager*>(
                        wl_registry_bind(registry, name, &wl_data_device_manager_interface, self.version));
                }
            },
            [](void*, wl_registry*, uint32_t) {}
        };
        wl_registry_add_listener(registry, &globals, this);
        wl_display_roundtrip(_glfw.wl.display);
        wl_registry_destroy(registry);
    }
    ~WaylandFileDrag() override {
        offers.clear();
        if (manager) wl_data_device_manager_destroy(manager);
    }
    void press() override {
        armed = _glfw.wl.pointerFocus == window;
        serial = _glfw.wl.serial;
    }
    void cancel() override { armed = false; }
    void release() override { armed = false; }
    bool begin(std::span<const std::filesystem::path> paths, double, double) override {
        if (!armed || !manager || !_glfw.wl.dataDevice || _glfw.wl.pointerFocus != window ||
            !api.create || !api.assign || !api.destroy || !api.prepare || !api.dispatch) return false;
        // Legacy sources have no finished event. Keep serving the last drop up
        // to the next drag, including writes the receiver has already requested.
        if (version < 3) for (auto& old : offers) old.retire = true;
        poll();
        // Publish the offer only after its resources and transfer thread exist.
        std::list<Offer> pending;
        auto& offer = pending.emplace_back(api);
        offer.uris = fileUriList(paths);
        offer.source = wl_data_device_manager_create_data_source(manager);
        if (!offer.source || !offer.queue) return false;
        api.assign(reinterpret_cast<wl_proxy*>(offer.source), offer.queue);
        wl_data_source_add_listener(offer.source, &Offer::listener, &offer);
        wl_data_source_offer(offer.source, "text/uri-list");
        if (version >= 3) wl_data_source_set_actions(offer.source, WL_DATA_DEVICE_MANAGER_DND_ACTION_COPY);
        offer.worker = std::jthread([&offer](std::stop_token stop) { offer.run(stop); });
        offers.splice(offers.end(), pending);
        wl_data_device_start_drag(_glfw.wl.dataDevice, offer.source, window->wl.surface, nullptr, serial);
        wl_display_flush(_glfw.wl.display);
        armed = false;
        return true;
    }
    void poll() override {
        offers.remove_if([](const Offer& offer) { return offer.finished.load(); });
    }
private:
    _GLFWwindow* window;
    wl_data_device_manager* manager = nullptr;
    uint32_t version = 0, serial = 0;
    bool armed = false;
    QueueAPI api;
    std::list<Offer> offers;
};
}

GLFWAPI FileDrag* createWaylandFileDrag(GLFWwindow* window) { return new WaylandFileDrag(window); }
}
