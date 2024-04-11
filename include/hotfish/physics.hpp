#ifndef INC_HOTFISH_PHYSICS_HPP
#define INC_HOTFISH_PHYSICS_HPP

#include <functional>
#include <iostream>
#include <list>
#include <stdexcept>
#include <tuple>
#include <typeindex>
#include <unordered_map>
#include <vector>

namespace hotfish {

#ifdef __CUDACC__
#define HOTFISH_CUDASHAREDFN __host__ __device__
#else
#define HOTFISH_CUDASHAREDFN
#endif

template <typename Float>
inline HOTFISH_CUDASHAREDFN Float lerp(Float t, Float v0, Float v1) {
#ifdef __CUDACC__
    return fma(t, v1, fma(-t, v0, v0));
#else
    return t * v1 + (1 - t) * v0;
#endif
}

template <typename Float>
inline HOTFISH_CUDASHAREDFN Float cond(bool condition, Float ifTrue,
                                       Float ifFalse) {
    Float s = (Float)condition;
    return lerp(s, ifFalse, ifTrue);
}

template <typename Float>
inline HOTFISH_CUDASHAREDFN Float safeDivide(Float numerator,
                                             Float denominator) {
    Float s = (Float)(denominator == 0);
    return (numerator * (1 - s)) / (denominator + s);
}

template <typename Float>
inline HOTFISH_CUDASHAREDFN Float square(Float x) {
    return x * x;
}

template <typename Float = float>
struct Tableaux {
    struct DormandPrince {
        static constexpr int steps = 7;
        static constexpr bool adaptive = true;
        Float tableau[7][7] = {
            {1 / 5.0, 1 / 5.0, 0, 0, 0, 0, 0},
            {3 / 10.0, 3 / 40.0, 9 / 40.0, 0, 0, 0, 0},
            {4 / 5.0, 44 / 45.0, -56 / 15.0, 32 / 9.0, 0, 0, 0},
            {8 / 9.0, 19372 / 6561.0, -25360 / 2187.0, 64448 / 6561.0,
             -212 / 729.0, 0, 0},
            {1.0, 9017 / 3168.0, -355 / 33.0, 46732 / 5247.0, 49 / 176.0,
             -5103 / 18656.0, 0},
            {1.0, 35 / 384.0, 0.0, 500 / 1113.0, 125 / 192.0, -2187 / 6784.0,
             11 / 84.0},

            {5179 / 57600.0, 0.0, 7571 / 16695.0, 393 / 640.0,
             -92097 / 339200.0, 187 / 2100.0, 1 / 40.0},
        };
    };
};

namespace helpers {

template <typename T>
struct MemberInspector {
    template <typename R, typename... A>
    struct FunctionType;

    template <typename R, typename... A>
    struct FunctionType<auto (T::*)(A...)->R> {
        using ReturnType = R;
        using Args = std::tuple<A...>;
    };
};

template <typename T, typename Enabled = void>
struct HasObjectIndex {
    static constexpr bool value = false;
    HOTFISH_CUDASHAREDFN inline static void setIndex(T& functor, int index) {}
};

template <typename T>
struct HasObjectIndex<
    T, std::enable_if_t<std::is_integral_v<decltype(T::objectIndex)>>> {
    static constexpr bool value = true;
    HOTFISH_CUDASHAREDFN inline static void setIndex(T& functor, int index) {
        functor.objectIndex = index;
    }
};

template <int n, typename Functor>
struct FunctorArg {
    using Function = decltype(&Functor::operator());
    using FunctionType =
        typename MemberInspector<Functor>::FunctionType<Function>;
    using ArgType = std::tuple_element_t<0, typename FunctionType::Args>;
    using ArgTypeBare = typename std::remove_cv<
        typename std::remove_reference<ArgType>::type>::type;
};

template <typename Object>
struct MemberDerivativeFunctor {
    using Derivative = decltype(std::declval<Object>().derivative());

    HOTFISH_CUDASHAREDFN Derivative operator()(const Object& obj) {
        return obj.derivative();
    }
};

template <typename Object, typename Interactor>
struct MemberInteractionFunctor {
    using Derivative = decltype(std::declval<Object>().interaction(
        std::declval<Interactor>()));

    HOTFISH_CUDASHAREDFN Derivative operator()(const Object& obj,
                                               const Interactor& interactor) {
        return obj.interaction(interactor);
    }
};

template <typename Object, typename Enabled = void>
struct DerivativeType {};

template <typename Object>
struct DerivativeType<Object,
                      std::enable_if_t<std::is_class_v<
                          decltype(std::declval<Object>().derivative())>>> {
    using Derivative = decltype(std::declval<Object>().derivative());
};

template <typename Functor>
HOTFISH_CUDASHAREDFN inline void setObjectIndex(Functor& fn, size_t i) {
    HasObjectIndex<Functor>::setIndex(fn, i);
}

}  // namespace helpers

template <typename Float>
struct SampleVariance {
    Float variance;
    int N;
    char pad[((sizeof(Float) + sizeof(int) + 15) & ~15ul) -
             (sizeof(Float) + sizeof(int))];

    HOTFISH_CUDASHAREDFN volatile SampleVariance& operator+=(
        const volatile SampleVariance& other) volatile {
        variance += other.variance;
        N += other.N;
        return *this;
    }

    HOTFISH_CUDASHAREDFN SampleVariance& operator+=(
        const SampleVariance& other) {
        variance += other.variance;
        N += other.N;
        return *this;
    }

    HOTFISH_CUDASHAREDFN Float populationError() const {
        return sqrt(safeDivide(variance, Float(N)));
    }
};

template <typename Float>
HOTFISH_CUDASHAREDFN SampleVariance<Float> sampleVariance(Float variance,
                                                          int N) {
    return SampleVariance<Float>{.variance = variance, .N = N};
}

template <typename... Float>
HOTFISH_CUDASHAREDFN auto variance(Float... differences) {
    auto sumSq = (square(differences) + ...);
    return sampleVariance(sumSq, sizeof...(differences));
}

template <typename PhysicsObject>
auto derivative() {
    return helpers::MemberDerivativeFunctor<PhysicsObject>();
}

template <typename PhysicsObject>
HOTFISH_CUDASHAREDFN auto objectVariance(const PhysicsObject& a,
                                         const PhysicsObject& b) {
    return sampleVariance((a - b) * (a - b), std::size(a));
}

#ifdef __CUDACC__

namespace helpers {

template <typename Struct, int padding>
struct Padded {
    Struct content;
    char pad[padding];

    __host__ __device__ Padded(const Struct& content) : content(content) {}
    __host__ __device__ operator Struct&() { return content; }
    __host__ __device__ operator const Struct&() const { return content; }
};

template <typename Object, typename Derivative, typename DerivativeFunctor,
          typename ObjectWrapper, typename DerivativeWrapper>
__global__ void initDerivatives(DerivativeWrapper* dH, ObjectWrapper* obj,
                                DerivativeFunctor f, size_t n) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        Object& o = obj[i];
        dH[i] = f(o);
    }
}

template <typename ObjectWrapper>
__global__ void copyObjects(ObjectWrapper* dst, ObjectWrapper* src, size_t n) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

template <typename Object, typename ObjectWrapper, typename Functor>
__global__ void each(Functor fn, ObjectWrapper* obj, size_t n) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        Object& o = obj[i];
        Functor f = fn;
        setObjectIndex(f, i);
        f(o);
    }
}

// Credit to Mark Harris for this parallel reduction code. Slightly modded.
// https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
template <unsigned int blockSize, typename Data>
__device__ void warpReduce(volatile Data* sdata, unsigned int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

template <typename Data>
__device__ void warpReduce(volatile Data* sdata, unsigned int tid,
                           unsigned int blockSize) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

template <typename Object, typename Derivative, typename Interactor,
          typename InteractionFunctor, typename ObjectWrapper,
          typename DerivativeWrapper, typename InteractorWrapper>
__global__ void addInteraction(DerivativeWrapper** dH_out,
                               DerivativeWrapper* dH_in, ObjectWrapper* obj,
                               InteractorWrapper* interactor,
                               InteractionFunctor f, size_t nObj,
                               size_t nInteractor) {
    // Layout as follows. Objects are on the rows (y), and their interactors are
    // on the columns (x). shared data span the block, so sdata corresponding to
    // a thread is at sdata[threadIdx.x + threadIdx.y*blockDim.x]. After
    // calculating we reduce sdata along the x-axis, so that the sums for each
    // object end up at sdata[threadIdx.y*blockDim.x]. This is then copied to
    // the output dH_out[blockIdx.x][objIdx] for later row-reduction.
    extern __shared__ DerivativeWrapper sdata[];
    const size_t intIdx_stride = gridDim.x * blockDim.x;
    const size_t objIdx_stride = gridDim.y * blockDim.y;
    const size_t colIdx = threadIdx.x;
    if (dH_out == nullptr) dH_out = &dH_in;
    for (size_t objIdx = blockIdx.y * blockDim.y + threadIdx.y; objIdx < nObj;
         objIdx += objIdx_stride) {
        auto result = Derivative();
        Object& a = obj[objIdx];
        int colCt = 0;
        for (size_t intIdx = blockIdx.x * blockDim.x + threadIdx.x;
             intIdx < nInteractor; intIdx += intIdx_stride) {
            Interactor& b = interactor[intIdx];
            result = result + f(a, b);
            ++colCt;
        }
        size_t s0 = threadIdx.y * blockDim.x;
        size_t sid = s0 + colIdx;
        sdata[sid] = result;
        __syncthreads();
        if (blockDim.x >= 512) { if (colIdx < 256) { sdata[sid] = result = result + sdata[sid + 256]; } __syncthreads(); }
        if (blockDim.x >= 256) { if (colIdx < 128) { sdata[sid] = result = result + sdata[sid + 128]; } __syncthreads(); }
        if (blockDim.x >= 128) { if (colIdx < 64)  { sdata[sid] = result = result + sdata[sid + 64]; }  __syncthreads(); }
        if (blockDim.x >= 64)  { if (colIdx < 32)  { sdata[sid] = result = result + sdata[sid + 32]; }  __syncthreads(); }
        if (blockDim.x >= 32)  { if (colIdx < 16)  { sdata[sid] = result = result + sdata[sid + 16]; }  __syncthreads(); }
        if (blockDim.x >= 16)  { if (colIdx < 8)   { sdata[sid] = result = result + sdata[sid + 8]; }  __syncthreads(); }
        if (blockDim.x >= 8)   { if (colIdx < 4)   { sdata[sid] = result = result + sdata[sid + 4]; }  __syncthreads(); }
        if (blockDim.x >= 4)   { if (colIdx < 2)   { sdata[sid] = result = result + sdata[sid + 2]; }  __syncthreads(); }
        if (blockDim.x >= 2)   { if (colIdx < 1)   { sdata[sid] = result = result + sdata[sid + 1]; }  __syncthreads(); }
        if (colIdx == 0) { 
            Derivative d_in = dH_in[objIdx];
            dH_out[blockIdx.x][objIdx] = d_in + result;
        }
    }
}

template <typename DerivativeWrapper, int steps>
struct DerivativePointers {
    using DerivativeWrapperPtr = DerivativeWrapper*;

    DerivativeWrapperPtr derivative[steps];
};

template <typename Object, typename Derivative, typename Tableau,
          typename Float, typename ObjectWrapper, typename DerivativePointers>
__global__ void rkSum(ObjectWrapper* obj_out, ObjectWrapper* obj_in,
                      DerivativePointers dH, Float dt, int rkStep,
                      int objectCount) {
    const size_t stride = gridDim.x * blockDim.x;
    const Tableau t = Tableau();
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < objectCount;
         i += stride) {
        Object y_i = obj_in[i];
        for (int j = 0; j <= rkStep; ++j) {
            Float w = dt * t.tableau[rkStep][j + 1];
            Derivative& d = dH.derivative[j][i];
            y_i = y_i + d * w;
        }
        obj_out[i] = y_i;
    }
}

template <typename Object, typename Derivative, typename Tableau,
          typename Float, typename ObjectWrapper, typename DerivativePointers>
__global__ void rkComputeError(SampleVariance<Float>* error,
                               ObjectWrapper* obj_next, ObjectWrapper* obj_cur,
                               DerivativePointers dH, Float dt, int rkStep,
                               int objectCount) {
    extern __shared__ SampleVariance<Float> vdata[];
    const size_t stride = gridDim.x * blockDim.x;
    const Tableau t = Tableau();
    SampleVariance<Float> variance{};
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < objectCount;
         i += stride) {
        Object& y_i = obj_next[i];
        Object y_e = obj_cur[i];
        for (int j = 0; j <= rkStep; ++j) {
            Float w = dt * t.tableau[rkStep][j];
            Derivative& d = dH.derivative[j][i];
            y_e = y_e + d * w;
        }
        variance += objectVariance(y_i, y_e);
    }
    const size_t tid = threadIdx.x;
    vdata[tid] = variance;
    __syncthreads();
    if (blockDim.x >= 512) {
        if (tid < 256) {
            vdata[tid] += vdata[tid + 256];
        }
        __syncthreads();
    }
    if (blockDim.x >= 256) {
        if (tid < 128) {
            vdata[tid] += vdata[tid + 128];
        }
        __syncthreads();
    }
    if (blockDim.x >= 128) {
        if (tid < 64) {
            vdata[tid] += vdata[tid + 64];
        }
        __syncthreads();
    }
    if (tid < 32) warpReduce(vdata, tid, blockDim.x);
    if (tid == 0) *error = vdata[0];
}

template <typename DerivativeWrapper>
class CudaPhysicsInteractionBase {
   public:
    virtual ~CudaPhysicsInteractionBase() = default;
    virtual void computeInteraction(DerivativeWrapper* dH) = 0;
};

template <typename Object, typename Derivative, typename Interactor,
          typename InteractionFunctor, typename ObjectWrapper,
          typename DerivativeWrapper, typename InteractorWrapper>
class CudaPhysicsInteraction
    : public CudaPhysicsInteractionBase<DerivativeWrapper> {
    typedef ObjectWrapper* ObjectWrapperPtr;
    typedef InteractorWrapper* InteractorWrapperPtr;

    char* cudaScratch;
    DerivativeWrapper** scratchPointers;
    int interactorCount;
    int objectCount;
    dim3 dimGrid, dimBlock;
    int sharedSize;
    const cudaDeviceProp& cudaProp;
    const std::vector<ObjectWrapper>& objectList;
    const std::vector<InteractorWrapper>& interactorList;
    const ObjectWrapperPtr& cudaObjects;
    const InteractorWrapperPtr& cudaInteractors;
    const InteractionFunctor& interaction;
    cudaStream_t stream;

    void ensureScratch() {
        const size_t nObj = objectList.size();
        const size_t nInt = interactorList.size();
        const size_t workAmount = nObj * nInt;
        if (nObj == objectCount && nInt == interactorCount) return;
        if (cudaScratch != nullptr) {
            cudaFree(cudaScratch);
            cudaScratch = nullptr;
        }
        scratchPointers = nullptr;
        size_t threads, width, height, occupancy = 0;
        int numBlocks;
        for (size_t maxThreads = 256; maxThreads <= cudaProp.maxThreadsPerBlock;
             maxThreads *= 2) {
            size_t w =
                std::min(std::min(std::min(nInt, cudaProp.sharedMemPerBlock /
                                                     sizeof(DerivativeWrapper)),
                                  maxThreads),
                         (size_t)cudaProp.maxThreadsDim[0]);
            size_t h = std::min(
                std::min(std::min(nObj, cudaProp.sharedMemPerBlock /
                                            (w * sizeof(DerivativeWrapper))),
                         maxThreads / w),
                (size_t)cudaProp.maxThreadsDim[1]);
            size_t t = w * h;
            int n;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &n,
                helpers::addInteraction<Object, Derivative, Interactor,
                                        InteractionFunctor, ObjectWrapper,
                                        DerivativeWrapper, InteractorWrapper>,
                t, 0);
            n *= cudaProp.multiProcessorCount;
            n = std::min(n, (int)((workAmount + t - 1) / t));
            size_t o = n * t;
            if (o > occupancy) {
                occupancy = o;
                width = w;
                height = h;
                numBlocks = n;
                threads = t;
            }
        }
        size_t gridRows =
            std::min((size_t)numBlocks, (nObj + height - 1) / height);
        size_t gridCols =
            numBlocks / gridRows;  // Round down! Can't exceed numBlocks.
        if (gridCols > 1) {
            std::vector<DerivativeWrapper*> sp;
            size_t scratchMem = gridCols * nObj * sizeof(DerivativeWrapper);
            size_t ptrMem = sizeof(DerivativeWrapper*) * gridCols;
            ptrMem = (ptrMem + 15) & ~15ul;
            cudaMalloc(&cudaScratch, ptrMem + scratchMem);
            char* base = cudaScratch + ptrMem;
            for (int i = 0; i < gridCols; ++i) {
                sp.push_back(reinterpret_cast<DerivativeWrapper*>(base));
                base += nObj * sizeof(DerivativeWrapper);
            }
            scratchPointers =
                reinterpret_cast<DerivativeWrapper**>(cudaScratch);
            cudaMemcpy(scratchPointers, sp.data(),
                       sizeof(DerivativeWrapper*) * gridCols,
                       cudaMemcpyHostToDevice);
        }
        dimGrid = dim3(gridCols, gridRows);
        dimBlock = dim3(width, height);
        sharedSize = threads * sizeof(DerivativeWrapper);
        objectCount = nObj;
        interactorCount = nInt;
    }

   public:
    CudaPhysicsInteraction(const cudaDeviceProp& deviceProp,
                           const std::vector<ObjectWrapper>& objectList,
                           const std::vector<InteractorWrapper>& interactorList,
                           const ObjectWrapperPtr& cudaObjects,
                           const InteractorWrapperPtr& cudaInteractors,
                           const InteractionFunctor& interaction,
                           cudaStream_t stream)
        : cudaProp(deviceProp),
          objectList(objectList),
          interactorList(interactorList),
          cudaObjects(cudaObjects),
          cudaInteractors(cudaInteractors),
          interaction(interaction),
          stream(stream) {
        cudaScratch = nullptr;
        objectCount = 0;
        interactorCount = 0;
        ensureScratch();
    }

    ~CudaPhysicsInteraction() {
        if (cudaScratch != nullptr) cudaFree(cudaScratch);
    }

    void computeInteraction(DerivativeWrapper* dH) override {
        ensureScratch();
        ObjectWrapperPtr objects = const_cast<ObjectWrapperPtr>(cudaObjects);
        InteractorWrapperPtr interactors =
            const_cast<InteractorWrapperPtr>(cudaInteractors);
        helpers::addInteraction<Object, Derivative, Interactor>
            <<<dimGrid, dimBlock, sharedSize, stream>>>(
                scratchPointers, dH, objects, interactors, interaction,
                objectCount, interactorCount);
    }
};

template <typename Float>
struct CudaPhysicsSharedState {
    SampleVariance<Float> variance;
};

template <typename Float>
class CudaPhysicsSubsystemBase {
   public:
    virtual ~CudaPhysicsSubsystemBase() = default;
    virtual void computeRungeKutteStep(Float dt, int rkStep) = 0;
    virtual void completeRungeKutteStep() = 0;
    virtual SampleVariance<Float> errorEstimate() = 0;
};

template <typename Float, typename Tableau, typename Object,
          typename Derivative>
class CudaPhysicsSubsystem : public CudaPhysicsSubsystemBase<Float> {
    static constexpr int numThreads = 32;
    static constexpr size_t objSize = (sizeof(Object) + 15) & ~15ul;
    static constexpr size_t drvSize = (sizeof(Derivative) + 15) & ~15ul;
    using PaddedObject = helpers::Padded<Object, objSize - sizeof(Object)>;
    using PaddedDerivative =
        helpers::Padded<Derivative, drvSize - sizeof(Derivative)>;
    using PaddedDerivativePtrs =
        DerivativePointers<PaddedDerivative, Tableau::steps>;
    using Interaction = CudaPhysicsInteractionBase<PaddedDerivative>;
    using SharedState = CudaPhysicsSharedState<Float>;

    std::vector<PaddedObject> objects;
    std::list<Interaction*> interactions;
    std::list<std::function<void()>> postprocesses;
    bool dataSyncRequired;
    char* cudaBlock;
    int gridSize;
    int maxReduce;
    int reduceGridSize;
    int reduceShared;
    SharedState* hostShared;
    SharedState* cudaShared;
    PaddedObject* cudaObjects;
    PaddedDerivativePtrs cudaDerivatives;
    PaddedObject* cudaNext;
    cudaDeviceProp cudaProp;
    cudaStream_t stream;
    std::function<void(PaddedDerivative*)> initializeDerivative;
    std::function<void()> calcGridSize;

    template <typename FunctionType>
    inline int calcNumBlocks(FunctionType function, int workAmount,
                             int threads = 32) {
        int numBlocks;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, function,
                                                      threads, 0);
        numBlocks *= cudaProp.multiProcessorCount;
        numBlocks = std::min(numBlocks, (workAmount + threads - 1) / threads);
        return numBlocks;
    }

    void syncData() {
        if (!dataSyncRequired) return;
        if (cudaBlock != 0) cudaFree(&cudaBlock);
        const size_t objListSize = objSize * objects.size();
        const size_t drvListSize = drvSize * objects.size();
        size_t memReq = 2 * objListSize + Tableau::steps * drvListSize;
        cudaMalloc(&cudaBlock, memReq);
        char* start = cudaBlock;
        cudaObjects = reinterpret_cast<PaddedObject*>(start);
        start += objListSize;
        cudaNext = reinterpret_cast<PaddedObject*>(start);
        start += objListSize;
        for (int i = 0; i < Tableau::steps; ++i) {
            cudaDerivatives.derivative[i] =
                reinterpret_cast<PaddedDerivative*>(start);
            start += drvListSize;
        }
        cudaMemcpy(cudaBlock, objects.data(), objListSize,
                   cudaMemcpyHostToDevice);
        calcGridSize();
        dataSyncRequired = false;
    }

   public:
    CudaPhysicsSubsystem() {
        int device;
        cudaGetDevice(&device);
        cudaGetDeviceProperties(&cudaProp, device);
        dataSyncRequired = true;
        maxReduce = sizeof(Derivative);
        cudaBlock = nullptr;
        cudaStreamCreate(&stream);
        cudaHostAlloc(&hostShared, sizeof(SharedState), cudaHostAllocMapped);
        cudaHostGetDevicePointer(&cudaShared, hostShared, 0);
        setDerivative(derivative<Object>());
    }

    ~CudaPhysicsSubsystem() {
        for (auto it : interactions) delete it;
        if (cudaBlock != nullptr) cudaFree(cudaBlock);
        cudaStreamDestroy(stream);
    }

    void addObject(const Object& object) {
        objects.emplace_back(object);
        dataSyncRequired = true;
    }

    template <typename DerivativeFunctor>
    void setDerivative(const DerivativeFunctor& derivativeFn) {
        initializeDerivative = [this, derivativeFn](PaddedDerivative* dH) {
            initDerivatives<Object, Derivative>
                <<<gridSize, numThreads, 0, stream>>>(
                    dH, cudaNext, derivativeFn, objects.size());
        };
        calcGridSize = [this]() {
            gridSize = calcNumBlocks(
                helpers::initDerivatives<Object, Derivative, DerivativeFunctor,
                                         PaddedObject, PaddedDerivative>,
                objects.size(), numThreads);
            reduceShared = maxReduce * objects.size();
            reduceGridSize = calcNumBlocks(
                helpers::rkComputeError<Object, Derivative, Tableau, Float,
                                        PaddedObject, PaddedDerivativePtrs>,
                objects.size(), numThreads);
        };
    }

    template <typename Interactor, typename Subsystem,
              typename InteractionFunctor>
    void addInteraction(Subsystem& subsystem,
                        const InteractionFunctor& interaction) {
        // int gridSize = calcNumBlocks(&fn, objects.size() *
        // subsystem.objects.size(), numThreads);
        using InteractorWrapper = typename Subsystem::PaddedObject;
        const std::vector<InteractorWrapper>& interactingObjects =
            subsystem.objects;
        interactions.emplace_back(
            new CudaPhysicsInteraction<Object, Derivative, Interactor,
                                       InteractionFunctor, PaddedObject,
                                       PaddedDerivative, InteractorWrapper>(
                cudaProp, objects, interactingObjects, cudaNext,
                subsystem.cudaNext, interaction, stream));
    }

    template <typename PostprocessFunctor>
    void addPostprocess(const PostprocessFunctor& postprocess) {
        postprocesses.push_back([this, postprocess]() {
            each<Object><<<gridSize, numThreads, 0, stream>>>(
                postprocess, cudaObjects, objects.size());
        });
    }

    void computeRungeKutteStep(Float dt, int rkStep) override {
        syncData();
        if (rkStep == 0)
            copyObjects<<<gridSize, numThreads, 0, stream>>>(
                cudaNext, cudaObjects, objects.size());
        if (rkStep < Tableau::steps - 1) {
            initializeDerivative(cudaDerivatives.derivative[rkStep]);
            for (auto it : interactions)
                it->computeInteraction(cudaDerivatives.derivative[rkStep]);
            rkSum<Object, Derivative, Tableau>
                <<<gridSize, numThreads, 0, stream>>>(cudaNext, cudaObjects,
                                                      cudaDerivatives, dt,
                                                      rkStep, objects.size());
        } else {
            rkComputeError<Object, Derivative, Tableau>
                <<<gridSize, numThreads, reduceShared, stream>>>(
                    &cudaShared->variance, cudaNext, cudaObjects,
                    cudaDerivatives, dt, rkStep, objects.size());
        }
    }

    void completeRungeKutteStep() override {
        copyObjects<<<gridSize, numThreads, 0, stream>>>(cudaObjects, cudaNext,
                                                         objects.size());
        for (auto& fn : postprocesses) fn();
    }

    SampleVariance<Float> errorEstimate() override {
        cudaStreamSynchronize(stream);
        return hostShared->variance;
    }
};

}  // namespace helpers

template <typename Float = float,
          typename Tableau = typename Tableaux<Float>::DormandPrince>
class CudaPhysicsEngine {
    using SubsystemBase = typename helpers::CudaPhysicsSubsystemBase<Float>;

    std::unordered_map<std::type_index, SubsystemBase*> subsystems;
    Float lowErrorThreshold;
    Float subdivideThreshold;
    Float minDeltaT;
    Float lastDeltaT;

    template <typename Object, typename Derivative>
    auto getSubsystem() {
        using SubsystemType =
            helpers::CudaPhysicsSubsystem<Float, Tableau, Object, Derivative>;
        auto ti = std::type_index(typeid(SubsystemType));
        auto it = subsystems.find(ti);
        SubsystemType* subsys;
        if (it == subsystems.end())
            subsystems[ti] = subsys = new SubsystemType();
        else
            subsys = dynamic_cast<SubsystemType*>(it->second);
        return subsys;
    }

    SampleVariance<Float> rkStep(Float dt) {
        for (int i = 0; i < Tableau::steps; ++i) {
            for (auto it : subsystems) it.second->computeRungeKutteStep(dt, i);
        }
        SampleVariance<Float> var{};
        for (auto it : subsystems) var += it.second->errorEstimate();
        return var;
    }

    void rkCommit() {
        for (auto it : subsystems) it.second->completeRungeKutteStep();
    }

   public:
    CudaPhysicsEngine() {
        static_assert(Tableau::adaptive,
                      "non-adaptive tableaux not yet implemented");

        subdivideThreshold = Float(1) / (1 << (sizeof(Float) + 6));
        lowErrorThreshold = subdivideThreshold / 8;
        minDeltaT =
            sizeof(Float) < 8 ? Float(1) / (1ul << 20) : Float(1) / (1ul << 48);
        lastDeltaT = 0;
    }

    ~CudaPhysicsEngine() {
        for (auto it : subsystems) delete it.second;
    }

    template <typename Object, typename DerivativeFunctor>
    void addSubsystem(const DerivativeFunctor& dH) {
        using Derivative =
            decltype(std::declval<DerivativeFunctor>()(std::declval<Object>()));
        auto subsys = getSubsystem<Object, Derivative>();
        subsys->setDerivative(dH);
    }

    template <typename Object,
              typename Derivative =
                  typename helpers::DerivativeType<Object>::Derivative>
    void addObject(const Object& object) {
        auto subsys = getSubsystem<Object, Derivative>();
        subsys->addObject(object);
    }

    template <
        typename InteractionFunctor,
        typename Object =
            typename helpers::FunctorArg<0, InteractionFunctor>::ArgTypeBare,
        typename Derivative =
            typename helpers::DerivativeType<Object>::Derivative,
        typename Interactor =
            typename helpers::FunctorArg<1, InteractionFunctor>::ArgTypeBare,
        typename InteractorDerivative =
            typename helpers::DerivativeType<Interactor>::Derivative>
    void addInteraction(const InteractionFunctor& interaction) {
        auto subsys = getSubsystem<Object, Derivative>();
        auto othersys = getSubsystem<Interactor, InteractorDerivative>();
        subsys->template addInteraction<Object>(*othersys, interaction);
    }

    template <typename PostprocessFunctor,
              typename Object = typename helpers::FunctorArg<
                  0, PostprocessFunctor>::ArgTypeBare,
              typename Derivative =
                  typename helpers::DerivativeType<Object>::Derivative>
    void addPostprocess(const PostprocessFunctor& postprocess) {
        auto subsys = getSubsystem<Object, Derivative>();
        subsys->template addPostprocess(postprocess);
    }

    void step(Float deltaT) {
        Float progress = 0;
        Float dt = (lastDeltaT == 0 ? deltaT : lastDeltaT);
        int count = 0;
        while (progress < deltaT) {
            lastDeltaT = dt;
            if (deltaT - progress - dt < lowErrorThreshold)
                dt = deltaT - progress;

            while (true) {
                auto var = rkStep(dt);
                ++count;
                auto err = var.populationError();
                if (err < subdivideThreshold || dt < minDeltaT) {
                    if (err < lowErrorThreshold && lastDeltaT == dt) {
                        dt *= 2;
                        lastDeltaT *= 2;
                    }
                    break;
                }
                dt /= 2;
                lastDeltaT /= 2;
            }
            rkCommit();
            progress += dt;
        }
    }
};

#endif  // __CUDACC__

}  // namespace hotfish

#endif // INC_HOTFISH_PHYSICS_HPP