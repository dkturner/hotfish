#ifndef INC_HOTFISH_PLATFORM_HPP
#define INC_HOTFISH_PLATFORM_HPP

#include <atomic>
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

/// @brief Error in the hotfish runtime (Vulkan management)
class hotfish_runtime_error : public std::runtime_error {
public:
    int error_code; ///< Error code
    /// @brief Construct with a message and a code
    hotfish_runtime_error(const char* message, int error_code)
        : std::runtime_error(message) {}
};

/// @brief Error in applicaton configuration (e.g. GPU feature mismatch)
class configuration_error : public hotfish_runtime_error {
public:
    /// @brief Construct with a message and a code
    configuration_error(const char* message, int error_code)
        : hotfish_runtime_error(message, error_code) {}
};

/// @brief GPU platform does not support the requested feature
class feature_not_available : public hotfish_runtime_error {
   public:
    /// @brief Construct with a message and a code
    feature_not_available(const char* message, int error_code)
        : hotfish_runtime_error(message, error_code) {}
};

/// @brief Construct a unique ID
/// @param base Prefix for the ID
/// @return A unique identifier
inline std::string uniqueId(std::string_view base = "x") {
    static std::atomic_uint counter {0};
    std::string id;
    id.reserve(base.size() + 12);
    id += base;
    id += std::to_string(counter++);
    return id;
}

} // namespace hotfish

#endif // INC_HOTFISH_PLATFORM_HPP
