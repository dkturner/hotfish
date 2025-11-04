#ifndef INC_HOTFISH_PLATFORM_HPP
#define INC_HOTFISH_PLATFORM_HPP

#include <stdexcept>

#if defined _WIN32 || defined __CYGWIN__
#ifdef BUILDING_HOTFISH_DLL
#ifdef __GNUC__
#define HOTFISH_PUBLIC __attribute__((dllexport))
#else
#define HOTFISH_PUBLIC \
    __declspec(dllexport)  // Note: actually gcc seems to also supports this
                           // syntax.
#endif
#else
#ifdef __GNUC__
#define HOTFISH_PUBLIC __attribute__((dllimport))
#else
#define HOTFISH_PUBLIC \
    __declspec(dllimport)  // Note: actually gcc seems to also supports this
                           // syntax.
#endif
#endif
#define HOTFISH_LOCAL
#else
#if __GNUC__ >= 4
#define HOTFISH_PUBLIC __attribute__((visibility("default")))
#define HOTFISH_LOCAL __attribute__((visibility("hidden")))
#else
#define HOTFISH_PUBLIC
#define HOTFISH_LOCAL
#endif
#endif

#ifdef __CUDACC__
#define HOTFISH_CUDASHAREDFN __host__ __device__
#else
#define HOTFISH_CUDASHAREDFN
#endif

namespace hotfish {

namespace future {

// Polyfills for C++20 features - we build internally with C++20 but only require C++17
// for end-users

#if __cpp_lib_to_address == 201711L
using std::to_address;
#else
template <typename T>
constexpr T* to_address(T* p) noexcept {
    static_assert(!std::is_function_v<T>);
    return p;
}

template <typename T>
constexpr auto to_address(const T& p) noexcept
    -> decltype(std::pointer_traits<T>::to_address(p)) {
    return std::pointer_traits<T>::to_address(p);
}

template <typename T, typename... U>
constexpr auto to_address(const T& p, U...) noexcept {
    return to_address(p.operator->());
}
#endif

}  // namespace future

class hotfish_runtime_error : public std::runtime_error {
   public:
    int error_code;
    hotfish_runtime_error(const char* message, int error_code)
        : std::runtime_error(message) {}
};

class configuration_error : public hotfish_runtime_error {
   public:
    configuration_error(const char* message, int error_code)
        : hotfish_runtime_error(message, error_code) {}
};

class feature_not_available : public hotfish_runtime_error {
   public:
    feature_not_available(const char* message, int error_code)
        : hotfish_runtime_error(message, error_code) {}
};

} // namespace hotfish

#endif // INC_HOTFISH_PLATFORM_HPP
