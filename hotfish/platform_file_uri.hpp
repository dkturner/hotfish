// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "platform_file_drag.hpp"
#include <string>

namespace hotfish::platform {

inline std::string fileUriList(std::span<const std::filesystem::path> paths) {
    constexpr char hex[] = "0123456789ABCDEF";
    std::string result;
    for (const auto& path : paths) {
        result += "file://";
        for (unsigned char c : path.native()) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                c == '/' || c == '-' || c == '.' || c == '_' || c == '~') {
                result += char(c);
            } else {
                result += '%';
                result += hex[c >> 4];
                result += hex[c & 15];
            }
        }
        result += "\r\n";
    }
    return result;
}

}
