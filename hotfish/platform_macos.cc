// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#import <AppKit/AppKit.h>
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <hotfish/hotfish.hpp>
#include "platform_file_drag.hpp"

@interface HotfishFileDragSource : NSObject <NSDraggingSource>
@end
@implementation HotfishFileDragSource
- (NSDragOperation)draggingSession:(NSDraggingSession*)session
    sourceOperationMaskForDraggingContext:(NSDraggingContext)context {
    return NSDragOperationCopy;
}
@end

namespace hotfish {
bool Window::setIcon(const std::optional<std::filesystem::path>& path) {
    @autoreleasepool {
        NSImage* icon = nil;
        if (path) {
            NSURL* url = [NSURL fileURLWithFileSystemRepresentation:path->c_str()
                                                        isDirectory:NO relativeToURL:nil];
            icon = [[NSImage alloc] initWithContentsOfURL:url];
            if (!icon.isValid)
                throw std::runtime_error("failed to load icon file");
        }
        NSApp.applicationIconImage = icon;
        return true;
    }
}
}

namespace hotfish::platform {
namespace {
class CocoaFileDrag final : public FileDrag {
public:
    explicit CocoaFileDrag(GLFWwindow* window) : window(glfwGetCocoaWindow(window)) {}

    void press() override {
        NSEvent* event = NSApp.currentEvent;
        pressEvent = event.window == window && event.type == NSEventTypeLeftMouseDown ? event : nil;
    }
    void release() override { pressEvent = nil; }
    void cancel() override { pressEvent = nil; }

    bool begin(std::span<const std::filesystem::path> paths, double, double) override {
        if (!pressEvent || !(NSEvent.pressedMouseButtons & 1)) return false;
        NSView* view = window.contentView;
        NSPoint point = [view convertPoint:pressEvent.locationInWindow fromView:nil];
        NSMutableArray<NSDraggingItem*>* items = [NSMutableArray arrayWithCapacity:paths.size()];
        for (const auto& path : paths) {
            NSURL* url = [NSURL fileURLWithFileSystemRepresentation:path.c_str()
                                                        isDirectory:std::filesystem::is_directory(path)
                                                      relativeToURL:nil];
            NSDraggingItem* item = [[NSDraggingItem alloc] initWithPasteboardWriter:url];
            NSImage* icon = [[NSWorkspace sharedWorkspace] iconForFile:url.path];
            [item setDraggingFrame:NSMakeRect(point.x - 16, point.y - 16, 32, 32) contents:icon];
            [items addObject:item];
        }
        NSDraggingSession* session = [view beginDraggingSessionWithItems:items event:pressEvent source:source];
        pressEvent = nil;
        return session != nil;
    }
private:
    NSWindow* window;
    NSEvent* pressEvent = nil;
    HotfishFileDragSource* source = [HotfishFileDragSource new];
};
}
std::unique_ptr<FileDrag> createFileDrag(GLFWwindow* window) { return std::make_unique<CocoaFileDrag>(window); }
}
