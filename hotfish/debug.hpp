#ifndef INC_HOTFISH_DEBUG_HPP
#define INC_HOTFISH_DEBUG_HPP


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


#ifdef NDEBUG

template<typename... Args>
inline void hf_dbg(const char* fmt, Args&&... args) {}

#else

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

template <typename... Args>
inline void hf_dbg(const char* fmt, Args&&... args) {
    std::vector<std::function<void()>> putters({
        ([&args]() { put(std::cerr, std::forward<Args>(args)); })...
    });
    while (*fmt != 0) {
        if (*fmt == '{') {
            if (*++fmt == '{') {
                std::cerr << '{';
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
            std::cerr << *fmt;
        }
        ++fmt;
    }
    std::cerr << std::endl;
}

#endif


#endif // INC_HOTFISH_DEBUG_HPP
