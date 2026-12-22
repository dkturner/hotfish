// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <memory>
#include <span>

struct GLFWwindow;

namespace hotfish::platform {

class FileDrag {
public:
    virtual ~FileDrag() = default;
    virtual void press() {}
    virtual void move(double, double) {}
    virtual void release() {}
    virtual void cancel() {}
    virtual void poll() {}
    virtual bool begin(std::span<const std::filesystem::path> paths, double x, double y) = 0;
};

std::unique_ptr<FileDrag> createFileDrag(GLFWwindow* window);

}
