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

/// @brief Type-erasing polymorphic iterator
/// @tparam T Reference type of the objects being iterated
template <class T>
class poly_iter {
    struct concept_t {
        virtual ~concept_t() = default;
        virtual std::unique_ptr<concept_t> clone() const = 0;
        virtual T& deref() const = 0;
        virtual void incr() = 0;
        virtual bool eq(const concept_t&) const = 0;
    };
    template <class It>
    struct model_t : concept_t {
        It it;
        explicit model_t(It i) : it(i) {}
        std::unique_ptr<concept_t> clone() const override {
            return std::make_unique<model_t>(*this);
        }
        T& deref() const override { return const_cast<T&>(*it); }
        void incr() override { ++it; }
        bool eq(const concept_t& o) const override {
            if (auto* m = dynamic_cast<const model_t*>(&o)) return it == m->it;
            return false;
        }
    };
    std::unique_ptr<concept_t> self;

public:
    /// @brief Iterator contract different_type
    using difference_type = std::ptrdiff_t;
    /// @brief Iterator contract value_type
    using value_type = std::remove_reference_t<T>;
    /// @brief Iterator contract reference
    using reference = T;
    /// @brief Iterator contract iterator_category
    using iterator_category = std::forward_iterator_tag;

    poly_iter() = default;
    /// @brief Initialize with a concrete iterator
    /// @tparam It Concrete iterator type
    /// @param i Concrete iterator
    template <class It>
    poly_iter(It i) : self(std::make_unique<model_t<It>>(i)) {}
    /// @brief Copy constructor
    /// @param o Iterator to copy
    poly_iter(const poly_iter& o) : self(o.self ? o.self->clone() : nullptr) {}
    /// @brief Assignment operator
    /// @param o Iterator to copy
    /// @return A reference to *this
    poly_iter& operator=(poly_iter o) {
        self = std::move(o.self);
        return *this;
    }

    /// @brief Dereference (get a reference to the object the iterator points to)
    reference operator*() const { return self->deref(); }

    /// @brief Move to the next object
    poly_iter& operator++() {
        self->incr();
        return *this;
    }
    /// @brief Equality comparison with another `poly_iter`
    bool operator==(const poly_iter& o) const {
        if (!self && !o.self) return true;
        if (!self || !o.self) return false;
        return self->eq(*o.self);
    }
    /// @brief Inequality comparison with another `poly_iter`
    bool operator!=(const poly_iter& o) const { return !(*this == o); }
};

/// @brief Type-erasing polymorphic range
/// @tparam T Reference type of the objects in the range
template <class T>
struct poly_range {
    poly_iter<T> b; ///< Beginning of the range
    poly_iter<T> e; ///< End of the range
    /// @brief Get an iterator for the beginning of the range
    poly_iter<T> begin() const { return b; }
    /// @brief Get an iterator for the end of the range
    poly_iter<T> end() const { return e; }
};

} // namespace hotfish

#endif // INC_HOTFISH_PLATFORM_HPP
