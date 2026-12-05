// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Compiler portability, generic iterators, diagnostics, and byte streams.

#ifndef INC_HOTFISH_PLATFORM_HPP
#define INC_HOTFISH_PLATFORM_HPP

#ifndef HOTFISH_PUBLIC
#if defined _WIN32 || defined __CYGWIN__
#ifdef BUILDING_HOTFISH_DLL
#ifdef __GNUC__
#define HOTFISH_PUBLIC __attribute__((dllexport))
#else
#define HOTFISH_PUBLIC __declspec(dllexport)
#endif
#else
#ifdef __GNUC__
#define HOTFISH_PUBLIC __attribute__((dllimport))
#else
#define HOTFISH_PUBLIC __declspec(dllimport)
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
#endif /* not defined HOTFISH_PUBLIC*/

#ifdef __cplusplus

#include <array>
#include <atomic>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <version>
#if __cpp_lib_ranges == 202406L
#include <ranges>
#endif

#ifdef __CUDACC__
/// Mark a function callable from host and device code when compiled with CUDA.
#define HOTFISH_CUDASHAREDFN __host__ __device__
#else
#define HOTFISH_CUDASHAREDFN
#endif

namespace hotfish {

namespace future {

// Polyfills for standard library features on toolchains that lack them.

#if __cpp_lib_to_address == 201711L
using std::to_address;
#else
/// Return the address represented by a raw object pointer.
template <typename T>
constexpr T* to_address(T* p) noexcept {
    static_assert(!std::is_function_v<T>);
    return p;
}

/// Use pointer_traits to obtain the address represented by a pointer-like object.
template <typename T>
constexpr auto to_address(const T& p) noexcept
    -> decltype(std::pointer_traits<T>::to_address(p)) {
    return std::pointer_traits<T>::to_address(p);
}

/// Follow operator-> when the pointer type supplies no pointer_traits conversion.
template <typename T, typename... U>
constexpr auto to_address(const T& p, U...) noexcept {
    return to_address(p.operator->());
}
#endif

#if __cpp_lib_ranges == 202406L
using std::views::keys;
#else

/// @brief Polyfill for std::views::keys_view
/// @tparam R Range or associative collection type
template <typename R>
class keys_view {
    R* range_;

public:
    /// @brief Construct with a reference to the collection
    explicit keys_view(R& r) : range_(&r) {}

    /// @brief Iterator for the keys view
    class iterator {
        using base_iterator = decltype(std::begin(std::declval<R&>()));
        base_iterator it_;

    public:
        /// @brief Iterator contract
        using iterator_category =
            typename std::iterator_traits<base_iterator>::iterator_category;
        /// @brief Iterator contract
        using value_type =
            typename std::remove_reference<decltype((*it_).first)>::type;
        /// @brief Iterator contract
        using reference = decltype((*it_).first);
        /// @brief Iterator contract
        using pointer = std::add_pointer_t<value_type>;
        /// @brief Iterator contract
        using difference_type =
            typename std::iterator_traits<base_iterator>::difference_type;

        /// @brief Construct with the base iterator
        explicit iterator(base_iterator it) : it_(it) {}

        /// @brief Move to the next item
        iterator& operator++() {
            ++it_;
            return *this;
        }
        /// @brief Move to the next item
        iterator operator++(int) {
            auto tmp = *this;
            ++it_;
            return tmp;
        }

        /// @brief Dereference
        reference operator*() const { return it_->first; }
        /// @brief Dereference
        pointer operator->() const { return std::addressof(it_->first); }
        /// @brief Equality comparison
        bool operator==(const iterator& other) const {
            return it_ == other.it_;
        }
        /// @brief Inequality comparison
        bool operator!=(const iterator& other) const {
            return it_ != other.it_;
        }
    };

    /// @brief Get an iterator for the beginning of the keys
    iterator begin() { return iterator(std::begin(*range_)); }
    /// @brief Get an iterator for the end of the keys
    iterator end() { return iterator(std::end(*range_)); }
};

/// @brief Get a view on the keys of an associative container
template <typename R>
inline keys_view<R> keys(R& r) {
    return keys_view<R>(r);
}

#endif

}  // namespace future

using future::keys;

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

    /// Construct an iterator with no underlying iterator.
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

    /// Default-initialize the iterator wrapper.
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

/// @brief Unsigned 128-bit integer type
struct uint128 {
    uint64_t low;  ///< low 64 bits
    uint64_t high; ///< high 64 bits
};

/// @brief Signed 128-bit integer type
struct int128 {
    uint64_t low; ///< low 64 bits
    int64_t high; ///< high 64 bits
};

#if defined(__SIZEOF_INT128__)

/// @brief Multiply two unsigned 64-bit integers to get a 128-bit unsigned
HOTFISH_CUDASHAREDFN static constexpr uint128 mul(uint64_t a, uint64_t b) {
    unsigned __int128 prod = a;
    prod *= b;
    return uint128{
        .low = (uint64_t)(prod & 0xffffffffffffffffull),
        .high = (uint64_t)(prod >> 64)
    };
}

/// @brief Multiply two signed 64-bit integers to get a 128-bit signed
HOTFISH_CUDASHAREDFN static constexpr int128 mul(int64_t a, int64_t b) {
    __int128 prod = a;
    prod *= b;
    return int128{
        .low = (uint64_t)(prod & 0xffffffffffffffffull),
        .high = (int64_t)(prod >> 64)
    };
}

#elif defined(_M_X64) || defined(_M_ARM64) || defined(_M_IA64)
#include <intrin.h>

/// @brief Multiply two unsigned 64-bit integers to get a 128-bit unsigned
static inline uint128 mul(uint64_t a, uint64_t b) {
    uint128 result;
    result.low = _umul128(a, b, &result.high);
    return result;
}

/// @brief Multiply two signed 64-bit integers to get a 128-bit signed
static inline int128 mul(int64_t a, int64_t b) {
    int128 result;
    result.low = _mul128(a, b, &result.high);
    return result;
}

#else

/// @brief Multiply two unsigned 64-bit integers to get a 128-bit unsigned
HOTFISH_CUDASHAREDFN static constexpr uint128 mul(uint64_t a, uint64_t b) {
    // https://stackoverflow.com/questions/28868367/getting-the-high-part-of-64-bit-integer-multiplication/
    uint64_t a_lo = (uint32_t)a;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b;
    uint64_t b_hi = b >> 32;

    uint64_t a_x_b_hi = a_hi * b_hi;
    uint64_t a_x_b_mid = a_hi * b_lo;
    uint64_t b_x_a_mid = b_hi * a_lo;
    uint64_t a_x_b_lo = a_lo * b_lo;

    uint64_t carry_bit = ((uint64_t)(uint32_t)a_x_b_mid +
                          (uint64_t)(uint32_t)b_x_a_mid + (a_x_b_lo >> 32)) >>
                         32;
    return uint128{
        .low = a_x_b_lo + ((a_x_b_mid + b_x_a_mid) << 32),
        .high = a_x_b_hi + (a_x_b_mid >> 32) + (b_x_a_mid >> 32) + carry_bit};
}

/// @brief Multiply two signed 64-bit integers to get a 128-bit signed
HOTFISH_CUDASHAREDFN static constexpr int128 mul(int64_t a, int64_t b) {
    bool sa = a < 0;
    bool sb = b < 0;
    if (sa) a = -a;
    if (sb) b = -b;
    auto r = mul((uint64_t)a, (uint64_t)b);
    if ((sa || sb) && (~sa || ~sb)) {
        r.low = ~r.low;
        r.high = ~r.high;
        ++r.low;
        if (r.low == 0)
            ++r.high;
    }
    return int128 {
        .low = (uint64_t)r.low,
        .high = (int64_t)r.high
    };
}

#endif

/// @brief Implementation of the SplitMix pseudo-random number generator
HOTFISH_CUDASHAREDFN constexpr uint64_t splitmix64(uint64_t x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// @brief Pseudo random number generator using Blackman and Vigna's xoshiro256++ algorithm
///
/// Compatible with std::random conventions.
/// See Vigna's PRNG Shootout at https://prng.di.unimi.it/.
class xoshiro256pp {
    uint64_t s[4];

    HOTFISH_CUDASHAREDFN static constexpr uint64_t rol64(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

public:
    constexpr static uint64_t default_seed = 0xbeef15f00de3bad7ull; ///< Default seed
    typedef uint64_t result_type; ///< Output type of the PRNG

    /// @brief Initialize with a seed
    /// @param val Seed value
    HOTFISH_CUDASHAREDFN xoshiro256pp(result_type val = default_seed) { seed(val); }
    /// @brief Initialize using another random number generator
    /// @tparam Sseq Type of RNG
    /// @param gen The generator
    template <typename Sseq> HOTFISH_CUDASHAREDFN xoshiro256pp(Sseq& gen) { seed(gen); }
    /// @brief Minimum return value
    HOTFISH_CUDASHAREDFN static result_type min() { return 0; }
    /// @brief Maximum return value
    HOTFISH_CUDASHAREDFN static result_type max() { return UINT64_MAX; }

    /// @brief Set the seed
    HOTFISH_CUDASHAREDFN void seed(result_type val = default_seed) {
        val = splitmix64(val);
        s[0] = val = splitmix64(val);
        s[1] = val = splitmix64(val);
        s[2] = val = splitmix64(val);
        s[3] = val = splitmix64(val);
    }

    /// @brief Set the seed from a generator
    /// @tparam Sseq Generator type - must support `generate(It begin, It end)`
    /// @param q Generator to use for seeing
    template <typename Sseq>
    HOTFISH_CUDASHAREDFN void seed(Sseq& q) {
        std::array<uint32_t, 8> x;
        q.generate(x.begin(), x.end());
        auto t = reinterpret_cast<uint64_t*>(x.data());
        s[0] = t[0]; s[1] = t[1]; s[2] = t[2]; s[3] = t[3];
    }

    /// @brief Generate a new pseudorandom number
    HOTFISH_CUDASHAREDFN result_type operator()() {
        uint64_t const result = rol64(s[0] + s[3], 23) + s[0];
        uint64_t const t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];

        s[2] ^= t;
        s[3] = rol64(s[3], 45);

        return result;
    }

    /// @brief Discard `z` samples
    HOTFISH_CUDASHAREDFN void discard(unsigned long long z) {
        for (; z > 0; --z)
            (*this)();
    }
};

/// @brief Multiply two 64-bit integers modulo a third
/// @param a First multiplicand
/// @param b Second multiplicand
/// @param m Modulus
/// @return The value of `(a * b) % m`
HOTFISH_CUDASHAREDFN constexpr auto mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    uint64_t two64m = (2 * (0x8000000000000000ull % m)) % m;
    auto p = mul(a % m, b % m);
    auto x = p.low % m;
    while (p.high != 0) {
        p = mul(p.high, two64m);
        x = (x + p.low) % m;
    }
    return x;
}

/// @brief Mix a sequence of hash codes (not commutative)
template <typename... Args>
HOTFISH_CUDASHAREDFN constexpr std::size_t hashmix(Args&&... args) {
    std::size_t h = 0;
    for (const std::size_t x : {args...})
        h ^= (x + 0x9e3779b9 + (h << 6) + (h >> 2));
    return h;
}

/// @brief Abstract base class for a data stream
///
/// All data streams must support copying to CPU memory locations;
/// some may support GPU-to-GPU copies.
class DataStream {
   public:
    virtual ~DataStream() = default;
    /// @brief Get the number of bytes remaining in the stream
    virtual std::size_t bytesRemaining() = 0;
    /// @brief Fetches a chunk of data from the stream
    /// @param dst Memory address to write to
    /// @param maxbytes Maximum bytes to write
    /// @return The number of bytes written; or 0 if the stream is finished
    virtual std::size_t fetchChunk(char* dst, std::size_t maxbytes) = 0;
};

/// @brief Convenience class for an empty data stream
class EmptyDataStream : public DataStream {
   public:
    std::size_t bytesRemaining() override { return 0; }
    std::size_t fetchChunk(char*, std::size_t) override { return 0; }
};

/// @brief Data stream for in-memory array types
/// @tparam T Type of data in the array
template <typename T>
class VectorDataStream : public DataStream {
    const char* data;
    std::size_t remain;

   public:
    /// @brief Construct from a `std::vector`
    ///
    /// The vector must have a lifetime at least as long as the stream.
    /// @tparam C The container type
    /// @param vec Vector to stream
    template <typename C>
    VectorDataStream(const C& vec) {
        using iterator = typename C::iterator;
        using value = typename iterator::value_type;
        static_assert(std::is_same_v<value, T>, "expected a container of T");
        data = reinterpret_cast<const char*>(vec.data());
        remain = sizeof(T) * vec.size();
    }

    /// @brief Construct from a pointer and an element count
    ///
    /// The pointer must have a lifetime at least as long as the stream.
    /// @param source Source data pointer
    /// @param count Number of elements of type `T` at the `source` address
    VectorDataStream(const T* source, std::size_t count) {
        data = reinterpret_cast<const char*>(source);
        remain = sizeof(T) * count;
    }

    std::size_t bytesRemaining() override { return remain; }

    std::size_t fetchChunk(char* dst, std::size_t size) override {
        std::size_t n = std::min(remain, size);
        if (n == 0) return 0;
        std::memcpy(dst, data, n);
        data += n;
        remain -= n;
        return n;
    }
};

/// @brief `DataStream` to read from a standard library `istream`
class StreamDataStream : public DataStream {
    std::istream* stream;
    std::size_t remain;
public:
    /// @brief Construct with a stream
    /// @param stream Reference to the stream
    StreamDataStream(std::istream& stream) : stream(&stream) {
        std::streampos original_pos = stream.tellg();
        stream.seekg(0, std::ios::end);
        std::streampos end_pos = stream.tellg();
        stream.seekg(original_pos);
        remain = end_pos - original_pos;
    }
    /// @brief Construct with a stream and a byte limit
    /// @param stream Reference to the stream
    /// @param byteCount Number of bytes to read
    StreamDataStream(std::istream& stream, size_t byteCount) : stream(&stream), remain(byteCount) {}
    std::size_t bytesRemaining() override { return remain; }
    std::size_t fetchChunk(char* dst, std::size_t size) override {
        stream->read(dst, size);
        if (!stream->good()) return 0;
        size_t nr = stream->gcount();
        remain -= nr;
        return nr;
    }
};

}  // namespace hotfish

#endif /* __cplusplus */

#endif /* INC_HOTFISH_PLATFORM_HPP */
