#define HOTFISH_SAUCE

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <deque>
#include <unordered_map>
#include <stdexcept>
#include <type_traits>

#include "tensor_common.hpp"

struct CudaArchInfo {
    int smMajor;
    int smMinor;
    int coresPerSM;
};

static int cudaCoresPerSM(int major, int minor)
{
    // Source: NVIDIA docs and common tables
    // Fallbacks are slightly conservative.
    switch (major) {
        case 9: return 128; // Hopper, Ada (compute 9.x, roughly)
        case 8: return 64;  // Ampere
        case 7: return 64;  // Volta / Turing
        case 6: return 64;  // Pascal
        case 5: return 128; // Maxwell
        case 3: return 192; // Kepler
        default: return 64;
    }
}

static double estimateCudaMemBandwidthGBs(const cudaDeviceProp& p)
{
    // memoryClockRate is in kHz, memoryBusWidth in bits
    // GDDR is double data rate, so:
    // BW (bytes/s) = 2 * clock(Hz) * busWidth(bits)/8
    const double memClockHz   = static_cast<double>(p.memoryClockRate) * 1000.0;
    const double busWidthBits = static_cast<double>(p.memoryBusWidth);
    const double bytesPerSec  = 2.0 * memClockHz * (busWidthBits / 8.0);
    const double gbPerSec     = bytesPerSec / 1e9; // GB/s (decimal)

    return gbPerSec;
}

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

template<typename Data>
struct TensorAccessor {
    Data* __restrict__ data;
    std::size_t numel;
    uint32_t ndim;
    uint32_t rshape[MAXDIM];
    uint32_t rstrides[MAXDIM];
};

template <typename Data>
static inline __host__ TensorAccessor<Data> accessor(HfTensor* t) {
    if (t == nullptr) return TensorAccessor<Data> {};
    char* data = static_cast<char*>(t->storage.data) + t->storage.byte_offset;
    TensorAccessor<Data> a;
    a.data = reinterpret_cast<Data*>(data);
    a.numel = t->numel;
    a.ndim = t->descriptor.ndim;
    int j = t->descriptor.ndim;
    for (int i = 0; i < t->descriptor.ndim; ++ i) {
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

template<typename Data>
static __global__ void compact(Data* __restrict__ dst, TensorAccessor<Data> src) {
    const size_t stride = gridDim.x * blockDim.x;

    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < src.numel; tid += stride) {
        uint32_t ofs = 0;
        size_t idx = tid;
        for (int i = 0; i < src.ndim; ++ i) {
            ofs += (idx % src.rshape[i]) * src.rstrides[i];
            idx /= src.rshape[i];
        }
        dst[tid] = src.data[ofs];
    }
}

template <typename Data>
static inline __device__ Data& fetch(const TensorAccessor<Data>& acc, const Offsets& ofs) {
    size_t idx = 0;
    for (int i = 0; i < acc.ndim; ++i) idx += ofs[i] * acc.rstrides[i];
    return acc.data[idx];
}

template <typename Data>
static inline __device__ void set(TensorAccessor<Data>& acc, const Offsets& ofs, Data value) {
    size_t idx = 0;
    for (int i = 0; i < acc.ndim; ++i) idx += ofs[i] * acc.rstrides[i];
    acc.data[idx] = value;
}

template <typename Data>
static __forceinline__ __device__ int sign(Data value) {
    return (Data(0) < value) - (value < Data(0));
}

static __forceinline__ __device__ int sign(uint8_t) { return 0; }
static __forceinline__ __device__ int sign(uint16_t) { return 0; }
static __forceinline__ __device__ int sign(uint32_t) { return 0; }
static __forceinline__ __device__ int sign(uint64_t) { return 0; }

template <typename Data>
static __forceinline__ __device__ Data avoidDivideByZero(Data value) {
    constexpr Data one = Data(1);
    const auto absSignValue = abs(sign(value));
    return (one * absSignValue) / (value + (absSignValue - one));
}

template <typename Data>
static __forceinline__ __device__ Data clamp(Data x, Data minval, Data maxval) {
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
static __forceinline__ __device__ Data mix(Data x, Data y, Data t) {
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
static __forceinline__ __device__ Data g_ln(Data x) {
    if constexpr (std::is_same_v<Data, float>) return logf(x);
    return log(x);
}

template <typename Data>
static __forceinline__ __device__ Data g_sqrt(Data x) {
    if constexpr (std::is_same_v<Data, float>) return sqrtf(x);
    return sqrt(x);
}

template <typename Data>
static __forceinline__ __device__ Data g_pow(Data x, Data y) {
    if constexpr (std::is_same_v<Data, float>) return powf(x, y);
    return pow(x, y);
}

template <typename Data>
static inline __device__ Data eval_teop(const TeopArgs<Data>& expr, const Offsets& ofs) {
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

template <typename Data>
static __global__ void eval_teop(TensorAccessor<Data> target, TeopArgs<Data> expr) {
    const size_t stride = gridDim.x * blockDim.x;
    Offsets ofs;

    for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < target.numel; tid += stride) {
        size_t idx = tid;
        for (int i = 0; i < target.ndim; ++i) {
            ofs[i] = idx % target.rshape[i];
            idx /= target.rshape[i];
        }
        set(target, ofs, eval_teop(expr, ofs));
    }
}

template <typename T>
class TensorMetadataCache {
    static constexpr size_t slabElements = (1 << 20) / sizeof(T);
    static constexpr size_t slabSize = slabElements * sizeof(T);

    std::vector<T*> slabs;
    std::deque<std::pair<int, int>> av;
    std::unordered_map<HfTensor*, std::pair<int, int>> lu;

    void addSlab() {
        T* data;
        if (cudaMalloc(&data, slabSize) != cudaSuccess)
            throw std::runtime_error("unable to allocate slab for tensor metadata cache");
        int s = slabs.size();
        slabs.push_back(data);
        for (int i = 0; i < slabElements; ++ i)
            av.push_back({s, i});
    }

public:
    ~TensorMetadataCache() {
        for (auto ptr : slabs)
            cudaFree(ptr);
    }

    template <typename Functor>
    T* get(HfTensor* t, Functor&& f) {
        auto it = lu.find(t);
        if (it != lu.end()) return slabs[it->second.first] + it->second.second;
        T data = std::forward<Functor>(f)(t);
        if (av.size() == 0) addSlab();
        auto loc = av.front();
        av.pop_front();
        cudaMemcpy(slabs[loc.first] + loc.second, &data, sizeof(T), cudaMemcpyHostToDevice);
        lu.emplace(t, loc);
        return slabs[loc.first] + loc.second;
    }

    void clear(HfTensor* t) {
        auto it = lu.find(t);
        if (it != lu.end()) {
            av.push_back(it->second);
            lu.erase(it);
        }
    }
};

class CudaTensorManager : public TensorManager {
    cudaDeviceProp deviceProps;
    TensorMetadataCache<TensorAccessor<void>> accessors;

    template <typename T>
    inline TensorAccessor<T>* accessorPtr(HfTensor* t) {
        if (t == nullptr) return nullptr;
        auto ptr = accessors.get(t, [](HfTensor* t) { return accessor<void>(t); });
        return reinterpret_cast<TensorAccessor<T>*>(ptr);
    }

    template <typename Data>
    inline Data loadConst(HfConstantValue k) {
        Data v;
        std::memcpy(&v, &k, sizeof(Data));
        return v;
    }

    template <typename Data>
    inline TeopArgs<Data> mapExpr(const HfTensorElementOpsExpr expr) {
        TeopArgs<Data> r;
        r.nops = expr.nops;
        r.numels = expr.numels;
        r.ndim = expr.ndim;
        for (int i = 0; i < HF_TEOP_MAX_DIMS; ++ i) {
            r.shape[i] = expr.shape[i];
            r.strides[i] = expr.strides[i];
        }
        for (int i = 0; i < HF_TEOP_MAX_INPUTS; ++i)
            r.inputs[i] = accessor<Data>((HfTensor*)expr.inputs[i]);
        for (int i = 0; i < HF_TEOP_MAX_CONSTS; ++ i)
            r.consts[i] = loadConst<Data>(expr.consts[i]);
        for (int i = 0; i < r.nops; ++ i)
            r.ops[i] = expr.ops[i];
        return r;
    }

    struct Compact {
        CudaTensorManager* self;

        Compact(CudaTensorManager* self) : self(self) {}
        template <typename Data>
        void operator ()(Data* dst, HfTensor* t) {
            constexpr int threads = 256;
            int blocks = (t->numel + threads - 1) / threads;
            compact<<<blocks, threads, 0>>>(dst, accessor<Data>(t));
        }
    } runCompact {this};

    struct Teop {
        CudaTensorManager* self;

        Teop(CudaTensorManager* self) : self(self) {}
        template <typename Data>
        void operator ()(HfTensor* target, const HfTensorElementOpsExpr& expr) {
            constexpr int threads = 256;
            int blocks = (target->numel + threads - 1) / threads;
            eval_teop<<<blocks, threads, 0>>>(accessor<Data>(target), self->mapExpr<Data>(expr));
        }
    } runTeop {this};

public:
    CudaTensorManager(int device) : TensorManager(HF_DEVICE_CUDA, (uint32_t)device) {
        cudaGetDeviceProperties(&deviceProps, device);
    }

    std::string name() const override {
        return std::string(deviceProps.name);
    }

    unsigned int computeScore() const override {
        constexpr double flopsPerCorePerCycle = 2.0;
        const int smCount   = deviceProps.multiProcessorCount;
        const int coresPer  = cudaCoresPerSM(deviceProps.major, deviceProps.minor);
        const int totalCores = smCount * coresPer;
        double clockGHz = double(deviceProps.clockRate) / 1e6;
        double gflops = clockGHz * totalCores * flopsPerCorePerCycle;
        double memGB = deviceProps.totalGlobalMem / (1024.0*1024.0*1024.0);
        double bwGBs = estimateCudaMemBandwidthGBs(deviceProps);
        double llus = 15.0;
        return ComputeScore::estimate(gflops, memGB, bwGBs, llus);
    }

    bool allocStorage(HfTensor* t) override {
        if (t->descriptor.layout != HF_DENSE) {
            t->storage = {};
            return true;
        }
        std::size_t total =
            hf_dtype_byte_size(t->descriptor.dtype) *
            ((t->descriptor.ndim == 0)
                ? 1
                : t->descriptor.strides[0] * t->descriptor.shape[0]);
        if (cudaMalloc(&t->storage.data, total) != cudaSuccess)
            return false;
        t->storage.deleter_ctx = nullptr;
        t->storage.deleter = [](void*, void* data) {
            cudaFree(data);
        };
        t->storage.byte_offset = 0;
        t->storage.byte_size = total;
        return true;
    }

    void release(HfTensor* t) override {
        accessors.clear(t);
    }

    void zero(HfTensor* t) override {
        cudaMemset(t->storage.data, 0, t->storage.byte_size);
    }

    void getData(HfTensor* t, void* data, uint32_t maxBytes) {
        if (t->descriptor.layout == HF_DENSE) {
            std::size_t copySize = std::min(maxBytes, t->storage.byte_size);
            cudaMemcpy(data, t->storage.data, copySize, cudaMemcpyDeviceToHost);
        } else if (t->descriptor.layout == HF_VIEW) {
            void* temp;
            std::size_t elsize = hf_dtype_byte_size(t->descriptor.dtype);
            if (cudaMalloc(&temp, t->numel * elsize) != cudaSuccess)
                throw std::runtime_error("cannot allocate temp buffer for tensor data copy");
            switch (elsize) {
                case 1: runCompact((char*)temp, t); break;
                case 2: runCompact((uint16_t*)temp, t); break;
                case 4: runCompact((uint32_t*)temp, t); break;
                case 8: runCompact((uint64_t*)temp, t); break;
            }
            std::size_t copySize = std::min(maxBytes, uint32_t(t->numel * elsize));
            cudaMemcpy(data, temp, copySize, cudaMemcpyDeviceToHost);
            cudaFree(temp);
        } else {
            throw std::logic_error("not implemented");
        }
    }

    void setData(HfTensor* t, const void* data) override {
        if (t->descriptor.layout != HF_DENSE)
            throw std::logic_error("not implemented");
        cudaMemcpy(t->storage.data, data, t->storage.byte_size, cudaMemcpyHostToDevice);
    }

    void teop(HfTensor* t, const HfTensorElementOpsExpr& expr) override {
        dispatch(t->descriptor.dtype, runTeop, t, expr);
    }
};

HOTFISH_LOCAL std::vector<TensorManagerPtr> createTensorCudaManagers() {
    std::vector<TensorManagerPtr> managers {};
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    for (int d = 0; d < deviceCount; ++ d)
        managers.emplace_back(std::make_unique<CudaTensorManager>(d));
    return managers;
}
