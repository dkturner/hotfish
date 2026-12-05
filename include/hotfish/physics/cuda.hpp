// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief CUDA storage, interaction kernels, and stream adapters for the physics engine.

#ifndef INC_HOTFISH_PHYSICS_CUDA_HPP
#define INC_HOTFISH_PHYSICS_CUDA_HPP
#ifdef __CUDACC__

#include <list>
#include <hotfish/physics/engine.hpp>

namespace hotfish {
namespace physics {


namespace helpers {

/// Extends a state or derivative record with a fixed amount of trailing storage.
template <typename Struct, int padding>
struct Padded {
    /// State or derivative stored in the padded record.
    Struct content;
    /// Trailing bytes used when laying out records in a CUDA array.
    char pad[padding];

    /// Copy the value into a padded record.
    __host__ __device__ Padded(const Struct& content) : content(content) {}
    /// Access the wrapped record as a mutable reference.
    __host__ __device__ operator Struct&() { return content; }
    /// Access the wrapped record as a read-only reference.
    __host__ __device__ operator const Struct&() const { return content; }
};

/// Evaluate the initial derivative for each object in the input array.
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

/// Copy object records between two device arrays.
template <typename ObjectWrapper>
__global__ void copyObjects(ObjectWrapper* dst, ObjectWrapper* src, size_t n) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

/// Invoke a device functor on each object and supply its index when the functor accepts one.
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
/// Sum the final warp of a shared-memory reduction with a compile-time block size.
template <unsigned int blockSize, typename Data>
__device__ void warpReduce(volatile Data* sdata, unsigned int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

/// Sum the final warp of a shared-memory reduction with the supplied block size.
template <typename Data>
__device__ void warpReduce(Data* sdata, unsigned int tid,
                           unsigned int blockSize) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

/// Evaluate pairwise interactions and accumulate contributions for each object.
/// Each x block writes a partial sum for every object it processes.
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
        if (blockDim.x >= 512) {
            if (colIdx < 256) {
                sdata[sid] = result = result + sdata[sid + 256];
            }
            __syncthreads();
        }
        if (blockDim.x >= 256) {
            if (colIdx < 128) {
                sdata[sid] = result = result + sdata[sid + 128];
            }
            __syncthreads();
        }
        if (blockDim.x >= 128) {
            if (colIdx < 64) {
                sdata[sid] = result = result + sdata[sid + 64];
            }
            __syncthreads();
        }
        if (blockDim.x >= 64) {
            if (colIdx < 32) {
                sdata[sid] = result = result + sdata[sid + 32];
            }
            __syncthreads();
        }
        if (blockDim.x >= 32) {
            if (colIdx < 16) {
                sdata[sid] = result = result + sdata[sid + 16];
            }
            __syncthreads();
        }
        if (blockDim.x >= 16) {
            if (colIdx < 8) {
                sdata[sid] = result = result + sdata[sid + 8];
            }
            __syncthreads();
        }
        if (blockDim.x >= 8) {
            if (colIdx < 4) {
                sdata[sid] = result = result + sdata[sid + 4];
            }
            __syncthreads();
        }
        if (blockDim.x >= 4) {
            if (colIdx < 2) {
                sdata[sid] = result = result + sdata[sid + 2];
            }
            __syncthreads();
        }
        if (blockDim.x >= 2) {
            if (colIdx < 1) {
                sdata[sid] = result = result + sdata[sid + 1];
            }
            __syncthreads();
        }
        if (colIdx == 0) {
            Derivative d_in = dH_in[objIdx];
            dH_out[blockIdx.x][objIdx] = d_in + result;
        }
    }
}

/// Stores one derivative-array pointer per integration stage.
template <typename DerivativeWrapper, int steps>
struct DerivativePointers {
    /// Device pointer to a stage's derivative records.
    using DerivativeWrapperPtr = DerivativeWrapper*;

    /// Derivative arrays in Runge-Kutta stage order.
    DerivativeWrapperPtr derivative[steps];
};

/// Compute a Runge-Kutta stage state from the original state and weighted derivatives.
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

/// Compare the main and embedded Runge-Kutta estimates and reduce error statistics.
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

/// Interface for a CUDA interaction that contributes to a stage's derivatives.
template <typename DerivativeWrapper>
class CudaPhysicsInteractionBase {
   public:
    virtual ~CudaPhysicsInteractionBase() = default;
    /// Enqueue the interaction using the supplied derivative storage.
    virtual void computeInteraction(DerivativeWrapper* dH) = 0;
};

/// Configures CUDA launches and scratch storage for a pairwise interaction.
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
    InteractionFunctor interaction;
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
    /// Initialize an interaction with borrowed state arrays and the supplied CUDA stream.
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

    /// Free the device scratch storage associated with this interaction.
    ~CudaPhysicsInteraction() {
        if (cudaScratch != nullptr) cudaFree(cudaScratch);
    }

    /// Recheck scratch storage and enqueue the interaction on its stream.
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

/// Error statistics shared by the CPU and CUDA simulation code.
template <typename Float>
struct CudaPhysicsSharedState {
    /// Aggregate estimate of integration error for the current step.
    SampleVariance<Float> variance;
};

/// Owns CUDA state and enqueues integration work for one object type.
template <typename Float, typename Tableau, typename Object, typename Derivative>
class CudaPhysicsSubsystem : public PhysicsSubsystemBase<Float> {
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
    /// Set up the subsystem on the current CUDA device and create its execution stream.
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

    /// Destroy the interaction objects, device state block, and execution stream.
    ~CudaPhysicsSubsystem() {
        for (auto it : interactions) delete it;
        if (cudaBlock != nullptr) cudaFree(cudaBlock);
        cudaStreamDestroy(stream);
    }

    /// Append an object to the host state and mark the device state for upload.
    void addObject(const Object& object) {
        objects.emplace_back(object);
        dataSyncRequired = true;
    }

    /// Supply the per-object derivative function called at each integration stage.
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

    /// Register a pairwise interaction with the objects managed by a second subsystem.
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

    /// Register a device functor to apply to the objects after integration.
    template <typename PostprocessFunctor>
    void addPostprocess(const PostprocessFunctor& postprocess) {
        postprocesses.push_back([this, postprocess]() {
            each<Object><<<gridSize, numThreads, 0, stream>>>(
                postprocess, cudaObjects, objects.size());
        });
    }

    void computeRungeKuttaStep(Float dt, int rkStep) override {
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

    void completeRungeKuttaPass() override {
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

/// @brief CUDA-based physics engine
/// @tparam Float Floating point type
/// @tparam Tableau Butcher tableau to use
template <typename Float = float,
          typename Tableau = typename Tableaux<Float>::DormandPrince>
class CudaPhysicsEngine
    : public PhysicsEngineBase<CudaPhysicsEngine<Float, Tableau>, Float, Tableau> {
    friend class PhysicsEngineBase<CudaPhysicsEngine<Float, Tableau>, Float, Tableau>;
    using Base = PhysicsEngineBase<CudaPhysicsEngine<Float, Tableau>, Float, Tableau>;

    template <typename Object, typename Derivative>
    auto getSubsystem() {
        using SubsystemType =
            helpers::CudaPhysicsSubsystem<Float, Tableau, Object, Derivative>;
        auto ti = std::type_index(typeid(SubsystemType));
        auto it = Base::subsystems.find(ti);
        SubsystemType* subsys;
        if (it == Base::subsystems.end())
            Base::subsystems[ti] = subsys = new SubsystemType();
        else
            subsys = dynamic_cast<SubsystemType*>(it->second);
        return subsys;
    }
};

} // namespace physics
} // namespace hotfish

#endif  // __CUDACC__
#endif  // INC_HOTFISH_PHYSICS_CUDA_HPP
