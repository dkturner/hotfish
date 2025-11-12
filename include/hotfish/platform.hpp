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
        virtual T deref() const = 0;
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
        T deref() const override {
            auto&& ref = *it;
            if constexpr (std::is_pointer_v<T>) {
                using P = std::remove_pointer_t<T>;
                return const_cast<T>(const_cast<P*>(std::addressof(ref)));
            } else {
                using R = std::remove_reference_t<T>;
                return const_cast<R&>(static_cast<const R&>(ref));
            }
        }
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
    /// @brief Move to the next object
    poly_iter operator++(int) {
        auto tmp = *this;
        ++ *this;
        return tmp;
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

/// @brief Iterator adaptor for collections of pointer wrappers (e.g. unique_ptr)
/// @tparam Iter Native collection iterator type
template <typename Iter>
class ptr_iterator {
    Iter it;

public:
    /// @brief Iterator contract iterator_category
    using iterator_category = typename std::iterator_traits<Iter>::iterator_category;
    /// @brief Iterator contract different_type
    using difference_type = typename std::iterator_traits<Iter>::difference_type;
    /// @brief Iterator contract value_type
    using value_type = typename std::remove_reference_t<decltype(*it)>::element_type;
    /// @brief Iterator contract pointer
    using pointer = value_type*;
    /// @brief Iterator contract reference
    using reference = value_type&;

    ptr_iterator() = default;
    /// @brief Construct with an underlying collection iterator
    explicit ptr_iterator(Iter i) : it(i) {}

    /// @brief Dereference
    reference operator*() const { return *it->get(); }  // or **it
    /// @brief Dereference
    pointer operator->() const { return it->get(); }

    /// @brief Move to the next object
    ptr_iterator& operator++() {
        ++it;
        return *this;
    }
    /// @brief Move to the next object
    ptr_iterator operator++(int) {
        auto tmp = *this;
        ++it;
        return tmp;
    }

    /// @brief Equality comparison
    bool operator==(const ptr_iterator& o) const { return it == o.it; }
    /// @brief Inequality comparison
    bool operator!=(const ptr_iterator& o) const { return it != o.it; }
};

/// @brief Manage output of diagnostic information
class Diagnostics {
public:
    /// @brief Enable diagnostic output
    /// @param ostr Stream to write to
    HOTFISH_PUBLIC static void enable(std::ostream& ostr);
    /// @brief Disable diagnostic output
    HOTFISH_PUBLIC static void disable();
};

} // namespace hotfish

#endif // INC_HOTFISH_PLATFORM_HPP
