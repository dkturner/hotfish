// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_DEBUG_HPP
#define INC_HOTFISH_DEBUG_HPP


#include <functional>
#include <iostream>
#include <sstream>
#include <typeinfo>

#ifdef __GNUG__
#include <cxxabi.h>

#include <cstdlib>
#include <memory>

inline std::string demangle(const char* name) {
    int status = -4;  // some arbitrary value to eliminate the compiler warning

    // enable c++11 by passing the flag -std=c++11 to g++
    std::unique_ptr<char, void (*)(void*)> res{
        abi::__cxa_demangle(name, NULL, NULL, &status), std::free};

    return (status == 0) ? res.get() : name;
}

#else

// does nothing if not g++
inline std::string demangle(const char* name) { return name; }

#endif


namespace {
    template <typename T>
    inline std::ostream& put(std::ostream& s, const T& x) { return s << x; }
    inline std::ostream& put(std::ostream& s, void* x) {
        return s << "@" << std::hex << reinterpret_cast<std::size_t>(x) << std::dec;
    }
    inline std::ostream& put(std::ostream& s, const std::type_info& x) {
        return s << demangle(x.name());
    }
    template <typename T>
    inline std::ostream& put(std::ostream& s, const std::vector<T>& vec) {
        s << "{ ";
        for (const auto& x : vec) {
            put(s, x);
            s << ", ";
        }
        return s << "}";
    }
}

namespace hotfish { extern std::ostream* diagnostic_output; }

template <typename... Args>
inline void hf_dbg(std::string_view channel, std::string_view format, Args&&... args) {
    if (hotfish::diagnostic_output == nullptr) return;
    std::ostream& str = *hotfish::diagnostic_output;
    std::vector<std::function<void()>> putters({
        ([&str, &args]() { put(str, std::forward<Args>(args)); })...
    });
    std::hash<std::string_view> h;
    str << "\033[" << (31 + h(channel) % 6) << "m" << channel << ": \033[0m";
    const char* fmt = format.data();
    const char* end = fmt + format.size();
    while (fmt < end) {
        if (*fmt == '{') {
            if (*++fmt == '{') {
                str << '{';
            } else {
                const char* begin = fmt;
                while (*fmt != '}' && *fmt != 0) ++fmt;
                if (*fmt == 0) break;
                const char* end = fmt;
                int i = std::stoi(std::string(begin, end));
                if (0 <= i && i < putters.size())
                    putters[i]();
            }
        } else {
            str << *fmt;
        }
        ++fmt;
    }
    str << std::endl;
}

#endif // INC_HOTFISH_DEBUG_HPP
