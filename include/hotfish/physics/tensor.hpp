// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief C++ tensor storage, views, and numerical utilities used by physics.

#ifndef INC_HOTFISH_PHYSICS_TENSOR_HPP
#define INC_HOTFISH_PHYSICS_TENSOR_HPP

#include <hotfish/physics/tensor.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hotfish::physics {

/// @brief Information about DTypes
/// @tparam T C++ type corresponding to DType
template <typename T>
struct dtype_of {
    /// Return the scalar type code. Specializations supply the codes for supported C++ types.
    static constexpr uint32_t dtype() {
        static_assert(std::is_same_v<void, void>, "invalid DType");
        return 0;
    }
};

/// @brief C types corresponding to DTypes
/// @tparam DType DType code
template <int DType> struct ctype_of;

/// Define both C++-to-code and code-to-C++ scalar type mappings.
#define HF_DECL_DTYPE(c_type, d_type)                                    \
    template <>                                                          \
    struct dtype_of<c_type> {                                            \
        static constexpr uint32_t dtype() { return (uint32_t)(d_type); } \
    };                                                                   \
    template <> struct ctype_of<d_type> { using type = c_type; };

HF_DECL_DTYPE(float, HF_FLOAT32)
HF_DECL_DTYPE(double, HF_FLOAT64)
HF_DECL_DTYPE(char, HF_INT8)
HF_DECL_DTYPE(int, HF_INT32)
HF_DECL_DTYPE(int64_t, HF_INT64)
HF_DECL_DTYPE(unsigned char, HF_UINT8)
HF_DECL_DTYPE(unsigned int, HF_UINT32)
HF_DECL_DTYPE(uint64_t, HF_UINT64)
#undef HF_DECL_DTYPE

// provision for a future small-short-lived allocator
/// Allocator used for the physics tensor shape and temporary element metadata.
template <typename T>
using small_alloc = std::allocator<T>;
/// Ordered extents of a physics tensor.
using Shape = std::vector<uint32_t, small_alloc<uint32_t>>;

/// @brief Calculate the product of a range
/// @tparam It Range iterator type
/// @param begin Beginning of the range
/// @param end End of the range
/// @return The product of the elements of the range
template <typename It>
auto product(It begin, It end) -> typename std::iterator_traits<It>::value_type {
    typename std::iterator_traits<It>::value_type x {1};
    while (begin != end) {
        x *= *begin;
        ++begin;
    }
    return x;
}

/// @brief Calculate the product of a range
/// @tparam Range Range collection type
/// @param r Range
/// @return `product(r.begin(), r.end())`
template <typename Range>
auto product(const Range& r) { return product(r.begin(), r.end()); }

/// @brief Slice taking the whole dimension
struct SliceAll {};

/// @brief Slice taking a single element and dropping the dimension
///
/// Negative indices are taken to be counted from the end of the dimension.
struct SliceIndex {
    int index; ///< Index to slice
};

/// @brief Slice taking a range of elements
///
/// The slice covers the sequence of indices:
///     start, start + step, start + 2*step, ...
/// up to but excluding `end`, after normalization to the dimension size. After normalization to a specific dimension
/// length `D`, indices are clamped to the range `[0, D]`, and the resulting slice may be empty.
///
struct SliceRange {
    int start = 0;                                  ///< Inclusive start index (may be negative).
    int end = std::numeric_limits<int32_t>::max();  ///< Exclusive end index (may be negative).
    int step = 1;  ///< Increment applied to the index between successive slice elements.
};

/// @brief Select all elements along a dimension
inline constexpr SliceAll all() { return SliceAll {}; }
/// @brief Select a specific index along a dimension, collapsing that dimension
inline constexpr SliceIndex index(int i) { return SliceIndex { i }; }
/// @brief Select a range of indices along a dimension
///
/// The slice covers the sequence of indices:
///     start, start + step, start + 2*step, ...
/// up to but excluding `end`, after normalization to the dimension size. After normalization to a specific dimension
/// length `D`, indices are clamped to the range `[0, D]`, and the resulting slice may be empty.
///
/// @param start Inclusive start index (may be negative).
/// @param end Exclusive end index (may be negative).
/// @param step Increment applied to the index between successive slice elements
inline constexpr SliceRange range(int start = 0, int end = std::numeric_limits<int32_t>::max(), int step = 1) {
    return SliceRange{start, end, step};
}

/// @brief Helper class for writing tensor literals
template <typename T>
struct TensorLiteral {
    /// Scalar type
    using Scalar = T;
    Shape shape;                          ///< Tensor shape
    std::vector<T, small_alloc<T>> data;  ///< Values

    /// @brief Construct from an initializer list
    TensorLiteral(std::initializer_list<T> values) {
        shape.push_back(values.size());
        data.reserve(values.size());
        data.insert(data.end(), values.begin(), values.end());
    }

    /// @brief Construct from a list of literals
    TensorLiteral(std::initializer_list<TensorLiteral> nested) {
        if (nested.size() == 0) return;
        auto it = nested.begin();
        auto inner_shape = it->shape;
        std::size_t inner_elems = it->data.size();
        for (const auto& lit : nested)
            if (lit.shape != inner_shape) throw std::runtime_error("non-rectangular Tensor initializer");
        shape.push_back(nested.size());
        shape.insert(shape.end(), inner_shape.begin(), inner_shape.end());
        data.reserve(inner_elems * nested.size());
        for (const auto& lit : nested) data.insert(data.end(), lit.data.begin(), lit.data.end());
    }
};

/// @brief Tensor representing a multidimensional array in device or main memory
class Tensor {
    HfDevice dev = {};
    HfTensor* h = nullptr;
    Shape s = {};
    std::vector<HfTensor*, small_alloc<HfTensor*>> inputs{};
    std::vector<HfConstantValue, small_alloc<HfConstantValue>> consts{};
    std::vector<HfTeopOpcode, small_alloc<HfTeopOpcode>> ops{};
    uint32_t dt = 0;

public:
    /// @brief Copy constructor
    Tensor(const Tensor& other) : h(other.h), s(other.s), dev(other.dev), dt(other.dt) { hf_tensor_inc_ref(h); }
    /// @brief Move constructor
    Tensor(Tensor&& other) noexcept = default;
    /// @brief Copy assignment
    Tensor& operator=(const Tensor& other) {
        if (h) hf_tensor_dec_ref(h);
        dev = other.dev;
        h = other.h;
        s = other.s;
        inputs = other.inputs;
        consts = other.consts;
        ops = other.ops;
        if (h) hf_tensor_inc_ref(h);
        return *this;
    }
    /// @brief Move assignment
    Tensor& operator=(Tensor&& other) noexcept = default;

    /// @brief Take ownership of an `HfTensor` handle
    HOTFISH_PUBLIC explicit Tensor(HfTensor* handle);

    /// @brief Construct from a tensor literal
    template <typename Scalar>
    Tensor(const TensorLiteral<Scalar>& array) {
        HfTensorDescriptor d;
        dev = defaultDevice();
        dt = dtype_of<Scalar>::dtype();
        s = array.shape;
        d.device = dev;
        d.dtype = dt;
        d.layout = HF_DENSE;
        d.ndim = s.size();
        d.shape = s.data();
        d.strides = nullptr;  // will be computed
        hf_tensor_alloc(&this->h, &d);
        hf_tensor_set_data(h, array.data.data());
    }

    /// @brief Construct from float literals
    Tensor(std::initializer_list<float> x) : Tensor(TensorLiteral<float>(x)) {}
    /// @brief Construct from float literals
    Tensor(std::initializer_list<TensorLiteral<float>> x) : Tensor(TensorLiteral<float>(x)) {}

    /// @brief Construct from a `float` constant
    explicit Tensor(float val) {
        ops.push_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_CONST));
        consts.push_back(HfConstantValue {.f32 = val});
        dt = HF_FLOAT32;
    }

    /// @brief Construct from a `double` constant
    explicit Tensor(double val) {
        ops.push_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_CONST));
        consts.push_back(HfConstantValue{.f64 = val});
        dt = HF_FLOAT64;
    }

    /// @brief Construct from an `int32_t` constant
    explicit Tensor(int32_t val) {
        ops.push_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_CONST));
        consts.push_back(HfConstantValue{.i32 = val});
        dt = HF_INT32;
    }

    /// @brief Construct from an `int64_t` constant
    explicit Tensor(int64_t val) {
        ops.push_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_CONST));
        consts.push_back(HfConstantValue{.i64 = val});
        dt = HF_INT64;
    }

    /// @brief Construct from a `uint32_t` constant
    explicit Tensor(uint32_t val) {
        ops.push_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_CONST));
        consts.push_back(HfConstantValue{.u32 = val});
        dt = HF_UINT32;
    }

    /// @brief Construct from a `uint64_t` constant
    explicit Tensor(uint64_t val) {
        ops.push_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_CONST));
        consts.push_back(HfConstantValue{.u64 = val});
        dt = HF_UINT64;
    }

    /// Release references to the stored tensor and the inputs of a deferred expression.
    ~Tensor() {
        if (h) hf_tensor_dec_ref(h);
        for (auto t : inputs) hf_tensor_dec_ref(t);
    }

    /// @brief Return `true` if the tensor is a scalar constant
    bool isScalarConst() const {
        return h == nullptr && ops.size() == 1 && ops[0].op == HF_TEOP_LOAD && ops[0].flags == HF_TEOP_ARG1_CONST;
    }

    /// @brief Get the shape of the tensor
    const Shape& shape() const { return s; }

    /// @brief Get the number of elements in the tensor (product of shape entries)
    HOTFISH_PUBLIC std::size_t numel() const;

    /// @brief Slice the tensor
    /// @tparam ...Args Slice argument types; one of `SliceAll`, `SliceIndex`, or `SliceRange`.
    /// @param ...args Slice arguments, one per dimension
    /// @return A tensor view mapping to the requested slice
    template <typename... Args>
    Tensor operator ()(Args&&... args) const {
        if (sizeof...(args) != s.size()) throw std::invalid_argument("invalid number of slice arguments");
        HfTensor* t = h;
        Tensor tmp(nullptr);
        if (!t) {
            compute(tmp);
            t = tmp.h;
        }
        std::vector<HfTensorSlice> slices;
        slices.reserve(s.size());
        int i = 0;
        (slices.emplace_back(makeSlice(i++, std::forward<Args>(args))), ...);
        HfTensor* st;
        if (hf_tensor_slice(t, slices.data(), &st) != HF_STATUS_OK)
            throw std::runtime_error("error slicing tensor");
        return Tensor(st);
    }

    /// @brief Broadcast this tensor to a new shape
    /// @param shape Shape to broadcast to
    /// @return A tensor view of the desired shape
    Tensor broadcast(const Shape& shape) const {
        if (shape.size() < s.size()) throw std::invalid_argument("broadcast can't shrink shape");
        HfTensor* t = h;
        Tensor tmp(nullptr);
        if (!t) {
            compute(tmp);
            t = tmp.h;
        }
        HfTensor *st;
        int result = hf_tensor_broadcast(t, shape.data(), shape.size(), &st);
        if (result == HF_STATUS_BAD_ARG) throw std::invalid_argument("cannot broadcast to requested shape");
        if (result == HF_STATUS_OK) return Tensor(st);
        throw std::invalid_argument("unexpected error while broadcasting tensor");
    }

    /// @brief Reshape this tensor
    /// @param shape New shape (same number of elements as old shape)
    /// @return A tensor view of the desired shape
    Tensor reshape(const Shape& shape) const {
        if (product(shape) != numel()) throw std::invalid_argument("incompatible shape for reshape");
        HfTensor* t = h;
        Tensor tmp(nullptr);
        if (!t) {
            compute(tmp);
            t = tmp.h;
        }
        HfTensor* st;
        int result = hf_tensor_reshape(t, shape.data(), shape.size(), &st);
        if (result == HF_STATUS_BAD_ARG) throw std::invalid_argument("cannot reshape to requested shape");
        if (result == HF_STATUS_OK) return Tensor(st);
        throw std::invalid_argument("unexpected error while reshaping tensor");
    }

    /// @brief Fetch the tensor data as a vector
    ///
    /// Note that this method may involve a device-to-host transfer. The returned data will follow
    /// the shape of the tensor, with the first shape element having the largest stride.
    ///
    /// @tparam T Data type to read (type conversion will be performed)
    /// @return A dense vector of data corresponding to the tensor data
    template <typename T>
    std::vector<T> data() const {
        if (h) {
            std::vector<T> r(numel());
            hf_tensor_get_data(h, r.data(), r.size() * sizeof(T));
            return r;
        } else if (ops.size() == 0) {
            return std::vector<T>();
        } else {
            Tensor out = like(*this);
            compute(out);
            return out.data<T>();
        }
    }

    /// @brief Add two tensors elementwise
    friend Tensor operator+(const Tensor& a, const Tensor& b) { return elementaryOp(HF_TEOP_ADD, a, b); }

    /// @brief Add a scalar to a tensor elementwise
    template <typename T>
    friend Tensor operator+(T a, const Tensor& b) { return elementaryOp(HF_TEOP_ADD, coerce(a, b.dt), b); }

    /// @brief Add a tensor and scalar elementwise
    template <typename T>
    friend Tensor operator+(const Tensor& a, T b) { return elementaryOp(HF_TEOP_ADD, a, coerce(b, a.dt)); }

    /// @brief Subtract two tensors elementwise
    friend Tensor operator-(const Tensor& a, const Tensor& b) { return elementaryOp(HF_TEOP_SUB, a, b); }

    /// @brief Subtract a tensor from a scalar elementwise
    template <typename T>
    friend Tensor operator-(T a, const Tensor& b) { return elementaryOp(HF_TEOP_SUB, coerce(a, b.dt), b); }

    /// @brief Subtract a scalar from a tensor elementwise
    template <typename T>
    friend Tensor operator-(const Tensor& a, T b) { return elementaryOp(HF_TEOP_SUB, a, coerce(b, a.dt)); }

    /// @brief Multiply two tensors elementwise
    friend Tensor operator*(const Tensor& a, const Tensor& b) { return elementaryOp(HF_TEOP_MUL, a, b); }

    /// @brief Multiply a scalar by a tensor elementwise
    template <typename T>
    friend Tensor operator*(T a, const Tensor& b) { return elementaryOp(HF_TEOP_MUL, coerce(a, b.dt), b); }

    /// @brief Multiply a tensor by a scalar elementwise
    template <typename T>
    friend Tensor operator*(const Tensor& a, T b) { return elementaryOp(HF_TEOP_MUL, a, coerce(b, a.dt)); }

    /// @brief Safe-divide two tensors elementwise
    friend Tensor operator/(const Tensor& a, const Tensor& b) { return elementaryOp(HF_TEOP_SAFEDIV, a, b); }

    /// @brief Safe-divide a scalar by a tensor elementwise
    template <typename T>
    friend Tensor operator/(T a, const Tensor& b) { return elementaryOp(HF_TEOP_SAFEDIV, coerce(a, b.dt), b); }

    /// @brief Safe-divide a tensor by a scalar elementwise
    template <typename T>
    friend Tensor operator/(const Tensor& a, T b) { return elementaryOp(HF_TEOP_SAFEDIV, a, coerce(b, a.dt)); }

    /// @brief Get the default device for new tensors
    static const HfDevice& defaultDevice() { return defDev(); }

    /// @brief Set the default device for new tensors
    static void defaultDevice(const HfDevice& dev) { defDev() = dev; }

    /// @brief Return a list of available devices
    static std::vector<HfDevice> availableDevices() {
        const HfDevice* devs;
        int count;
        hf_available_devices(&devs, &count);
        return std::vector<HfDevice>(devs, devs + count);
    }

    /// @brief Construct a tensor similar to another
    /// @param t Tensor to use as a template
    /// @return A tensor with the same shape and dtype as `t`
    static Tensor like(const Tensor& t) {
        const HfTensorDescriptor d{.device = t.dev,
                                   .dtype = t.dt,
                                   .layout = HF_DENSE,
                                   .ndim = uint32_t(t.s.size()),
                                   .shape = const_cast<uint32_t*>(t.s.data()),
                                   .strides = nullptr};
        HfTensor* h;
        if (hf_tensor_alloc(&h, &d) != HF_STATUS_OK) throw std::runtime_error("error allocating tensor");
        return Tensor(h);
    }

private:
    enum BroadcastResult { BC_NO_CHANGE = 0, BC_LEFT = 1, BC_RIGHT = 2, BC_BOTH = 3, BC_INCOMPAT = -1 };

    static HfDevice chooseDev() {
        const HfDevice* devs;
        int count;
        hf_available_devices(&devs, &count);
        return devs[0];
    }

    static HfDevice& defDev() {
        static HfDevice dev = chooseDev();
        return dev;
    }

    template <typename T>
    static inline Tensor coerce(T value, uint32_t dtype) {
        switch (dtype) {
            case HF_FLOAT32: return Tensor(float(value));
            case HF_FLOAT64: return Tensor(double(value));
            case HF_INT32:   return Tensor(int32_t(value));
            case HF_INT64:   return Tensor(int64_t(value));
            case HF_UINT32:  return Tensor(uint32_t(value));
            case HF_UINT64:  return Tensor(uint64_t(value));
        }
        throw std::runtime_error("type coercion not supported");
    }

    static inline void clamp(int& i, int n) {
        if (i < 0) i += n;
        if (i < 0) i = 0;
        if (i >= n) i = n - 1;
    }

    inline HfTensorSlice makeSlice(int i, SliceAll) const {
        return { 0, s[i], 1, false };
    }

    inline HfTensorSlice makeSlice(int i, SliceIndex idx) const {
        clamp(idx.index, s[i]);
        return { uint32_t(idx.index), 1, 1, true };
    }

    inline HfTensorSlice makeSlice(int i, SliceRange r) const {
        clamp(r.start, s[i]);
        if (r.end < 0) r.end += s[i];
        if (r.end < 0) r.end = 0;
        if (r.end > s[i]) r.end = s[i];
        if (r.step < 1) throw std::out_of_range("negative or zero step not supported");
        uint32_t count = 0;
        if (r.end > r.start) {
            const int span = r.end - r.start;
            count = uint32_t((span + r.step - 1) / r.step);
        }
        const bool collapse = (count <= 1 && r.start == r.end);
        return { uint32_t(r.start), count, uint32_t(r.step), collapse };
    }

    HOTFISH_PUBLIC void compute(Tensor& out) const;

    static inline HfTeopOpcode op(int opcode, int flags, int arg1 = 0, int arg2 = 0) {
        return {uint8_t(opcode), uint8_t(flags), uint8_t(arg1), uint8_t(arg2)};
    }

    static inline HfTensor* maybeBroadcast(HfTensor* t, bool broadcast, const Shape& shape) {
        if (broadcast) {
            if (hf_tensor_broadcast(t, shape.data(), shape.size(), &t) != HF_STATUS_OK)
                throw std::runtime_error("error broadcasting for teop");
        } else {
            hf_tensor_inc_ref(t);
        }
        return t;
    }

    static inline Tensor elementaryOp(int opcode, const Tensor& a, const Tensor& b) {
        if (!a.isScalarConst() && !b.isScalarConst())
            if (a.dev.device_index != b.dev.device_index || a.dev.device_type != b.dev.device_type)
                throw std::runtime_error("attempt to combine tensors from different devices");
        if (a.dt != b.dt) throw std::runtime_error("not implemented");
        Shape shape;
        auto bc = broadcastShape(a, b, shape);
        if (bc == BC_INCOMPAT) throw std::runtime_error("can't broadcast shapes");
        // TODO: check whether we're exceeding limits on TEOP kernel parameters
        Tensor t(nullptr);
        t.dev = a.isScalarConst() ? b.dev : a.dev;
        t.dt = a.dt;
        t.s = shape;
        t.inputs.reserve(std::max(a.inputs.size(), size_t(1)) + std::max(b.inputs.size(), size_t(1)));
        t.consts.reserve(a.consts.size() + b.consts.size());
        t.ops.reserve(1 + std::max(a.ops.size(), size_t(1)) + std::max(b.ops.size(), size_t(1)));
        if (a.ops.size() == 0) {
            t.inputs.push_back(maybeBroadcast(a.h, bc & BC_LEFT, shape));
            t.ops.emplace_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_INPUT, 0, 0));
        } else {
            for (auto pi : a.inputs)
                t.inputs.push_back(maybeBroadcast(pi, bc & BC_LEFT, shape));
            t.consts.insert(t.consts.end(), a.consts.begin(), a.consts.end());
            t.ops.insert(t.ops.end(), a.ops.begin(), a.ops.end());
        }
        if (b.ops.size() == 0) {
            int idx = t.inputs.size();
            t.inputs.push_back(maybeBroadcast(b.h, bc & BC_RIGHT, shape));
            t.ops.emplace_back(op(HF_TEOP_LOAD, HF_TEOP_ARG1_INPUT, idx, 0));
        } else {
            int i_ofs = t.inputs.size();
            int k_ofs = t.consts.size();
            for (auto pi : b.inputs)
                t.inputs.push_back(maybeBroadcast(pi, bc & BC_RIGHT, shape));
            t.consts.insert(t.consts.end(), b.consts.begin(), b.consts.end());
            for (auto op : b.ops) {
                switch (op.flags & HF_TEOP_ARG1_LOC) {
                    case HF_TEOP_ARG1_INPUT:
                        op.arg1 += i_ofs;
                        break;
                    case HF_TEOP_ARG1_CONST:
                        op.arg1 += k_ofs;
                        break;
                }
                switch (op.flags & HF_TEOP_ARG2_LOC) {
                    case HF_TEOP_ARG2_INPUT:
                        op.arg2 += i_ofs;
                        break;
                    case HF_TEOP_ARG2_CONST:
                        op.arg2 += k_ofs;
                        break;
                }
                t.ops.push_back(op);
            }
        }
        t.ops.emplace_back(op(opcode, HF_TEOP_ARG1_STACK | HF_TEOP_ARG2_STACK, 0, 0));
        return t;
    }

    static inline BroadcastResult broadcastShape(const Tensor& a, const Tensor& b, Shape& shape) {
        BroadcastResult r = BC_NO_CHANGE;
        shape.resize(std::max(a.s.size(), b.s.size()));
        int j = a.s.size() - 1;
        int k = b.s.size() - 1;
        int p = shape.size() - 1;
        for (int i = 0; i < shape.size(); ++i) {
            int x = j < 0 ? 1 : a.s[j];
            int y = k < 0 ? 1 : b.s[k];
            if (x == y) {
                shape[p] = x;
            } else if (x == 1) {
                r = BroadcastResult(r | BC_LEFT);
                shape[p] = y;
            } else if (y == 1) {
                r = BroadcastResult(r | BC_RIGHT);
                shape[p] = x;
            } else {
                return BC_INCOMPAT;
            }
            --j, --k, --p;
        }
        return r;
    }
};

}  // namespace hotfish::physics

#endif  // INC_HOTFISH_PHYSICS_TENSOR_HPP
