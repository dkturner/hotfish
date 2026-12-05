// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_TENSOR_COMMON_HPP
#define INC_HOTFISH_TENSOR_COMMON_HPP

#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <hotfish/physics/tensor.hpp>

#ifdef __CUDACC__
#define HF_RESTRICT __restrict__
#define HF_HOST __host__
#define HF_DEVICE __device__
#define HF_INLINE __host__ __device__ __forceinline__
#else
#include <numeric>
using std::max;
using std::min;
#if defined(__GNUCC__) || defined(__clang)
#define HF_RESTRICT __restrict__
#else
#define HF_RESTRICT
#endif
#define HF_HOST
#define HF_DEVICE
#define HF_INLINE inline
#endif

class TensorManager;

struct HfTensorStorage {
    void* data;
    uint32_t byte_offset;
    uint32_t byte_size;
    HfTensorDeleter deleter;
    void* deleter_ctx;
};

struct HfTensor {
    std::atomic<int32_t> refcount{1};
    TensorManager* manager;
    HfTensorDescriptor descriptor;
    HfTensorStorage storage;
    std::size_t numel;
};

class TensorManager {
public:
    const HfDevice device;
    TensorManager(uint32_t deviceType, uint32_t deviceIndex) : device { deviceType, deviceIndex } {}
    virtual ~TensorManager() = default;
    virtual std::string name() const = 0;
    virtual unsigned int computeScore() const = 0;
    virtual bool allocStorage(HfTensor* t) = 0;
    virtual void release(HfTensor* t) = 0;
    virtual void zero(HfTensor* t) = 0;
    virtual void getData(HfTensor* t, void* data, uint32_t maxBytes) = 0;
    virtual void setData(HfTensor* t, const void* data) = 0;
    virtual void teop(HfTensor* t, const HfTensorElementOpsExpr& expr) = 0;
};

using TensorManagerPtr = std::unique_ptr<TensorManager>;

struct AvailableDevices {
    std::vector<TensorManagerPtr> managers;
    std::vector<HfDevice> devices;
};

HOTFISH_LOCAL const AvailableDevices& availableDevices();
HOTFISH_LOCAL TensorManagerPtr createTensorCpuManager();

#ifdef BUILDING_HOTFISH_CUDA_SUPPORT
HOTFISH_LOCAL std::vector<TensorManagerPtr> createTensorCudaManagers();
#endif

struct ComputeScore {
    static constexpr double wFlops = 1.0;
    static constexpr double wBW    = 0.6;
    static constexpr double wMem   = 0.3;
    static constexpr double wLat   = 0.4;

    static constexpr unsigned int estimate(double gflops, double memGB, double bwGBs, double llus) {
        double score =
            wFlops * std::log10(std::max(gflops, 1.0))
            +  wBW * std::log10(std::max(bwGBs, 1.0))
            + wMem * std::log10(std::max(memGB, 0.1))
            - wLat * std::log10(std::max(llus, 1.0));
        return (unsigned int)(1000.0 * score);
    }
};

template <typename Functor, typename... Args>
static inline void dispatch(uint32_t dtype, Functor&& f, Args&&... args) {
    switch (dtype) {
        // case HF_FLOAT16_754:
        //     std::forward<Functor>(f).template operator()<__half>(std::forward<Args>(args)...);
        //     break;
        // case HF_FLOAT16_BF16:
        //     std::forward<Functor>(f).template operator()<__nv_bfloat16>(std::forward<Args>(args)...);
        //     break;
        case HF_FLOAT32:
            std::forward<Functor>(f).template operator()<float>(std::forward<Args>(args)...);
            break;
        case HF_FLOAT64:
            std::forward<Functor>(f).template operator()<double>(std::forward<Args>(args)...);
            break;
        case HF_INT8:
            std::forward<Functor>(f).template operator()<int8_t>(std::forward<Args>(args)...);
            break;
        case HF_INT16:
            std::forward<Functor>(f).template operator()<int16_t>(std::forward<Args>(args)...);
            break;
        case HF_INT32:
            std::forward<Functor>(f).template operator()<int32_t>(std::forward<Args>(args)...);
            break;
        case HF_INT64:
            std::forward<Functor>(f).template operator()<int64_t>(std::forward<Args>(args)...);
            break;
        case HF_UINT8:
            std::forward<Functor>(f).template operator()<uint8_t>(std::forward<Args>(args)...);
            break;
        case HF_UINT16:
            std::forward<Functor>(f).template operator()<uint16_t>(std::forward<Args>(args)...);
            break;
        case HF_UINT32:
            std::forward<Functor>(f).template operator()<uint32_t>(std::forward<Args>(args)...);
            break;
        case HF_UINT64:
            std::forward<Functor>(f).template operator()<uint64_t>(std::forward<Args>(args)...);
            break;
        default:
            throw std::runtime_error("dtype not supported");
    }
}

constexpr int MAXDIM = HF_TENSOR_MAX_DIMS;
constexpr int MAXSTACK = HF_TEOP_MAX_OPS;

typedef int Offsets[MAXDIM];

template <typename Data>
struct TensorAccessor {
    Data* HF_RESTRICT data;
    std::size_t numel;
    uint32_t ndim;
    uint32_t rshape[MAXDIM];
    uint32_t rstrides[MAXDIM];
};

template <typename Data>
static inline HF_HOST TensorAccessor<Data> accessor(HfTensor* t) {
    if (t == nullptr) return TensorAccessor<Data>{};
    char* data = static_cast<char*>(t->storage.data) + t->storage.byte_offset;
    TensorAccessor<Data> a;
    a.data = reinterpret_cast<Data*>(data);
    a.numel = t->numel;
    a.ndim = t->descriptor.ndim;
    int j = t->descriptor.ndim;
    for (int i = 0; i < t->descriptor.ndim; ++i) {
        --j;
        a.rshape[i] = t->descriptor.shape[j];
        a.rstrides[i] = t->descriptor.strides[j];
    }
    return a;
}

template <typename Data>
struct TeopArgs {
    uint32_t nops;
    uint32_t numels;
    uint32_t ndim;
    uint32_t shape[HF_TEOP_MAX_DIMS];
    uint32_t strides[HF_TEOP_MAX_DIMS];
    TensorAccessor<Data> inputs[HF_TEOP_MAX_INPUTS];
    Data consts[HF_TEOP_MAX_CONSTS];
    HfTeopBytecode ops[HF_TEOP_MAX_OPS];
};

template <typename Data>
static inline Data loadConst(HfConstantValue k) {
    Data v;
    std::memcpy(&v, &k, sizeof(Data));
    return v;
}

template <typename Data>
static inline TeopArgs<Data> mapExpr(const HfTensorElementOpsExpr expr) {
    TeopArgs<Data> r;
    r.nops = expr.nops;
    r.numels = expr.numels;
    r.ndim = expr.ndim;
    for (int i = 0; i < HF_TEOP_MAX_DIMS; ++i) {
        r.shape[i] = expr.shape[i];
        r.strides[i] = expr.strides[i];
    }
    for (int i = 0; i < HF_TEOP_MAX_INPUTS; ++i) r.inputs[i] = accessor<Data>((HfTensor*)expr.inputs[i]);
    for (int i = 0; i < HF_TEOP_MAX_CONSTS; ++i) r.consts[i] = loadConst<Data>(expr.consts[i]);
    for (int i = 0; i < r.nops; ++i) r.ops[i] = expr.ops[i];
    return r;
}

template <typename Data>
static HF_INLINE Data& fetch(const TensorAccessor<Data>& acc, const Offsets& ofs) {
    size_t idx = 0;
    for (int i = 0; i < acc.ndim; ++i) idx += ofs[i] * acc.rstrides[i];
    return acc.data[idx];
}

template <typename Data>
static HF_INLINE void set(TensorAccessor<Data>& acc, const Offsets& ofs, Data value) {
    size_t idx = 0;
    for (int i = 0; i < acc.ndim; ++i) idx += ofs[i] * acc.rstrides[i];
    acc.data[idx] = value;
}

template <typename Data>
static HF_INLINE int sign(Data value) {
    return (Data(0) < value) - (value < Data(0));
}

static HF_INLINE int sign(uint8_t) { return 0; }
static HF_INLINE int sign(uint16_t) { return 0; }
static HF_INLINE int sign(uint32_t) { return 0; }
static HF_INLINE int sign(uint64_t) { return 0; }

template <typename Data>
static HF_INLINE Data avoidDivideByZero(Data value) {
    constexpr Data one = Data(1);
    const auto absSignValue = abs(sign(value));
    return (one * absSignValue) / (value + (absSignValue - one));
}

template <typename Data>
static HF_INLINE Data clamp(Data x, Data minval, Data maxval) {
    if constexpr (std::is_floating_point<Data>::value) {
        if constexpr (std::is_same<Data, float>::value) {
            return fminf(fmaxf(x, minval), maxval);
        } else {
            return fmin(fmax(x, minval), maxval);
        }
    } else {
        return max(min(x, maxval), minval);
    }
}

template <typename Data>
static HF_INLINE Data mix(Data x, Data y, Data t) {
    if constexpr (std::is_integral<Data>::value) {
        using U = typename std::make_unsigned<Data>::type;
        const U mask = static_cast<U>(0) - static_cast<U>(t != Data(0));
        return static_cast<Data>((static_cast<U>(x) & ~mask) | (static_cast<U>(y) & mask));
    } else if constexpr (std::is_same<Data, float>::value) {
        return fmaf(y - x, t, x);
    } else {
        return fma(y - x, t, x);
    }
}

template <typename Data>
static HF_INLINE Data g_ln(Data x) {
    if constexpr (std::is_same_v<Data, float>) return logf(x);
    return log(x);
}

template <typename Data>
static HF_INLINE Data g_sqrt(Data x) {
    if constexpr (std::is_same_v<Data, float>) return sqrtf(x);
    return sqrt(x);
}

template <typename Data>
static HF_INLINE Data g_pow(Data x, Data y) {
    if constexpr (std::is_same_v<Data, float>) return powf(x, y);
    return pow(x, y);
}

template <typename Data>
static inline HF_DEVICE Data eval_teop(const TeopArgs<Data>& expr, const Offsets& ofs) {
    Data stack[MAXSTACK];
    int sp = 0;
    Data arg1, arg2;
    for (int i = 0; i < expr.nops; ++ i) {
        const auto op = expr.ops[i].opcode;
        switch (op.flags & HF_TEOP_ARG2_LOC) {
            case HF_TEOP_ARG2_STACK: arg2 = stack[--sp]; break;
            case HF_TEOP_ARG2_INPUT: arg2 = fetch(expr.inputs[op.arg2], ofs); break;
            case HF_TEOP_ARG2_CONST: arg2 = expr.consts[op.arg2]; break;
            default: arg2 = Data{};
        }
        switch (op.flags & HF_TEOP_ARG1_LOC) {
            case HF_TEOP_ARG1_STACK: arg1 = stack[--sp]; break;
            case HF_TEOP_ARG1_INPUT: arg1 = fetch(expr.inputs[op.arg1], ofs); break;
            case HF_TEOP_ARG1_CONST: arg1 = expr.consts[op.arg1]; break;
            default: arg1 = Data{};
        }
        switch (op.op) {
            case HF_TEOP_LOAD:    stack[sp++] = arg1; break;
            case HF_TEOP_ADD:     stack[sp++] = arg1 + arg2; break;
            case HF_TEOP_SUB:     stack[sp++] = arg1 - arg2; break;
            case HF_TEOP_MUL:     stack[sp++] = arg1 * arg2; break;
            case HF_TEOP_DIV:     stack[sp++] = arg1 / arg2; break;
            case HF_TEOP_SAFEDIV: stack[sp++] = arg1 * avoidDivideByZero(arg2); break;
            case HF_TEOP_FMA:     stack[sp-1] += arg1 * arg2; break;
            case HF_TEOP_NEG:     stack[sp++] = -arg1; break;
            case HF_TEOP_LN:      stack[sp++] = g_ln(arg1); break;
            case HF_TEOP_SQRT:    stack[sp++] = g_sqrt(arg1); break;
            case HF_TEOP_POW:     stack[sp++] = g_pow(arg1, arg2); break;
            case HF_TEOP_CLAMP:   stack[sp-1] = clamp(stack[sp-1], arg1, arg2); break;
            case HF_TEOP_MIX:     stack[sp-1] = mix(arg1, arg2, stack[sp-1]); break;
        }
    }
    return stack[sp-1];
}

#endif // INC_HOTFISH_TENSOR_COMMON_HPP
