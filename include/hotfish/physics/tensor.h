// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief C99 tensor storage, views, and DLPack interchange for the physics layer.

#ifndef INC_HOTFISH_PHYSICS_TENSOR_H
#define INC_HOTFISH_PHYSICS_TENSOR_H

#include <stddef.h>
#include <stdint.h>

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
#define HOTFISH_PUBLIC  /**< Exported symbol */
#define HOTFISH_LOCAL   /**< Internal linkage */
#endif
#endif
#endif /* not defined HOTFISH_PUBLIC */

#if defined(__GNUC__) || defined(__clang__)
#define HF_PACK(Decl) Decl __attribute__((__packed__))
#elif defined(_MSC_VER)
#define HF_PACK(Decl) __pragma(pack(push, 1)) Decl __pragma(pack(pop))
#else
#error "Compiler not supported"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Return status codes */
enum HfStatus {
    HF_STATUS_OK          = 0, /**< Completed with no errors */
    HF_STATUS_BAD_ARG     = 1, /**< Invalid argument */
    HF_STATUS_ERROR       = 2, /**< Error occurred */
    HF_STATUS_UNSUPPORTED = 3, /**< Type or operation not supported */
};

/** Device types for tensor storage, compatible with DLPack definitions */
enum HfDeviceType { 
    HF_DEVICE_CPU      = 1,  /**< Tensor is in CPU memory */
    HF_DEVICE_CUDA     = 2,  /**< Tensor is in CUDA memory */
    HF_DEVICE_CUDAHOST = 3,  /**< Tensor is in pinned CUDA memory */
    HF_DEVICE_CUDAMM   = 13, /**< Tensor is in cudaMallocManaged unified memory */
    HF_DEVICE_VULKAN   = 7   /**< Tensor is in a Vulkan buffer */
};

/** Device identifier */
typedef struct HfDevice {
    uint32_t device_type;  /**< One of `HfDeviceType` */
    uint32_t device_index; /**< Device index (device-specific) */
} HfDevice;

/** Data types for tensor storage, compatible with hotfish::DType */
enum HfDType {
    HF_FLOAT8_E4M3  = 0x000, /**< 8-bit float, E4M3 format */
    HF_FLOAT8_E5M2  = 0x100, /**< 8-bit float, E5M2 format */
    HF_FLOAT16_754  = 0x001, /**< 16-bit float, IEEE 754 half-precision format */
    HF_FLOAT16_BF16 = 0x101, /**< 16-bit float, NVIDIA bfloat16 format */
    HF_FLOAT32 = 0x02,       /**< 32-bit float */
    HF_FLOAT64 = 0x03,       /**< 64-bit float */
    HF_INT8 = 0x10,          /**< 8-bit signed */
    HF_INT16 = 0x11,         /**< 16-bit signed */
    HF_INT32 = 0x12,         /**< 32-bit signed */
    HF_INT64 = 0x13,         /**< 64-bit signed */
    HF_UINT8 = 0x20,         /**< 8-bit unsigned */
    HF_UINT16 = 0x21,        /**< 16-bit unsigned */
    HF_UINT32 = 0x22,        /**< 32-bit unsigned */
    HF_UINT64 = 0x23         /**< 64-bit unsigned */
};

/** Tensor data layout */
enum HfTensorLayout {
    HF_DENSE = 0,  /**< Dense arrays */
    HF_COO   = 1,  /**< cuSparse coordinate layout */
    HF_CSR   = 2,  /**< cuSparse compressed sparse row layout */
    HF_SELL  = 3,  /**< cuSparse Sliced Ellpack */
    HF_VIEW  = 4,  /**< A view on a dense array */
};

/** Tensor descriptor */
typedef struct HfTensorDescriptor {
    HfDevice device;   /**< Device storing the tensor */
    uint32_t dtype;    /**< From the `HfDType` enumeration */
    uint32_t layout;   /**< From the `HfTensorLayout` enumeration */
    uint32_t ndim;     /**< Number of dimensions */
    uint32_t* shape;   /**< Shape array */
    uint32_t* strides; /**< Strides array, or nullptr if compact */
} HfTensorDescriptor;

/** Tensor type (opaque) */
typedef struct HfTensor HfTensor;

/** Slice of a tensor along a dimension */
typedef struct HfTensorSlice {
    uint32_t start;   /**< Start index */
    uint32_t count;   /**< Number of elements to take */
    uint32_t stride;  /**< Stride between successive elements to take */
    bool collapse;    /**< If `true`, collapses the dimension, in which case `count` must be 0 or 1 */
} HfTensorSlice;

/** Elementwise operations on tensors */
enum HfTeopOperation {
    HF_TEOP_NOOP    = 0x00,      /**< No operation */
    HF_TEOP_LOAD    = 0x01,      /**< Load arg1 onto the stack */
    HF_TEOP_ADD     = 0x02,      /**< Add */
    HF_TEOP_SUB     = 0x03,      /**< Subtract */
    HF_TEOP_MUL     = 0x04,      /**< Multiply */
    HF_TEOP_DIV     = 0x05,      /**< Divide */
    HF_TEOP_SAFEDIV = 0x06,      /**< Divide, unless the denominator is zero, in which case store zero */
    HF_TEOP_FMA     = 0x07,      /**< Fused multiply-add */
    HF_TEOP_NEG     = 0x08,      /**< Negate */
    HF_TEOP_EXP     = 0x09,      /**< Exponentiate */
    HF_TEOP_LN      = 0x0A,      /**< Natural logarithm */
    HF_TEOP_SQRT    = 0x0B,      /**< Square root */
    HF_TEOP_POW     = 0x0C,      /**< Raise to a power */
    HF_TEOP_CLAMP   = 0x0D,      /**< Clamp top of stack to range given by arguments */
    HF_TEOP_MIX     = 0x0E       /**< Linear interpolate between arg 1 and arg 2 using top-of-stack */
};

/** @brief Tensor opcodes for primitive elementwise ops
 * 
 * The bytecode layout is (little-endian): [opcode] [flags] [arg1] [arg2]
 * Flags will indicate whether the argument is popped from the stack, or
 * looked up in either the `inputs` or `consts` array.
 * 
 * If both arguments are on the stack, arg2 will be popped first, so that
 * for example when performing a division the numerator must be calculated
 * before the denominator.
 * 
 * In the case of `HF_TEOP_CLAMP` and `HF_TEOP_MIX`, if any of arg1 and arg2
 * are stack-based, these will be popped first, followed by the value to
 * clamp or the mixing factor respectively.
 * 
 */
HF_PACK(typedef struct HfTeopOpcode {
    uint8_t op;    /**< The operation */
    uint8_t flags; /**< The flags */
    uint8_t arg1;  /**< The first argument location */
    uint8_t arg2;  /**< The second argument location */
}) HfTeopOpcode;

/** Union to treat bytecode as a 32-bit word or an opcode struct */
typedef union HfTeopBytecode {
    HfTeopOpcode opcode; /**< Opcode structure */
    uint32_t bytecode;   /**< Bytecode value */
} HfTeopBytecode;

/** Flags component of an elementwise operation opcode */
enum HfTeopFlags {
    HF_TEOP_ARG1_STACK = 0x01, /**< Arg1 is popped from the stack */
    HF_TEOP_ARG1_INPUT = 0x02, /**< Arg1 is in the `input` array */
    HF_TEOP_ARG1_CONST = 0x03, /**< Arg1 is in the `const` array */
    HF_TEOP_ARG1_LOC   = 0x03, /**< Bitmask for arg1's location */
    HF_TEOP_ARG2_STACK = 0x04, /**< Arg2 is popped from the stack */
    HF_TEOP_ARG2_INPUT = 0x08, /**< Arg2 is in the `input` array */
    HF_TEOP_ARG2_CONST = 0x0C, /**< Arg2 is in the `const` array */
    HF_TEOP_ARG2_LOC   = 0x0C, /**< Bitmask for arg2's location */
};

#define HF_TEOP_MAX_DIMS    8  /**< Max dimensions for elementwise ops expression */
#define HF_TEOP_MAX_INPUTS 19  /**< Max inputs in an elementwise ops expression */
#define HF_TEOP_MAX_CONSTS 19  /**< Max constants in an elementwise ops expression */
#define HF_TEOP_MAX_OPS    32  /**< Max operations in an elementwise ops expression */
#define HF_TENSOR_MAX_DIMS HF_TEOP_MAX_DIMS  /**< Limit max dims to TEOP max dims for now */

/** @brief A constant value passed to an elementwise primitive operation expression */
typedef union HfConstantValue {
    uint8_t u8;    /**< 8-bit unsigned */
    uint16_t u16;  /**< 16-bit unsigned */
    uint32_t u32;  /**< 32-bit unsigned */
    uint64_t u64;  /**< 64-bit unsigned */
    float f32;     /**< 32-bit floating point */
    double f64;    /**< 64-bit floating point */
    int8_t i8;     /**< 8-bit signed */
    int16_t i16;   /**< 16-bit signed */
    int32_t i32;   /**< 32-bit signed */
    int64_t i64;   /**< 64-bit signed */
    void* vp;      /**< Pointer type (internal use only) */
} HfConstantValue;

/** @brief An expression in terms of elementwise primitive tensor ops
 * 
 * Rather than implementing many tiny kernels, we have a very simple stack-based interpreter
 * for primitive elementwise operations on tensors. This allows, for example, passing an
 * argument like `9.8 * velocity` to a physics function without launching a kernel to
 * run the multiplication. Because every thread takes the same branches, this is relatively
 * compute-efficient (outweighing the launch latency significantly). However, it means that
 * a 512-byte structure is passed for each tensor argument, which limits the number of
 * physics function arguments to 8 on older architectures which have a limit of 4,096 bytes
 * for kernel launch arguments.
 */
HF_PACK(typedef struct HfTensorElementOpsExpr {
    uint32_t dtype;                             /**< DType of the resulting expression elements */
    uint32_t nops;                              /**< Number of operations */
    uint32_t numels;                            /**< Total number of elements */
    uint32_t ndim;                              /**< Number of dimensions */
    uint32_t shape[HF_TEOP_MAX_DIMS];           /**< Tensor shape */
    uint32_t strides[HF_TEOP_MAX_DIMS];         /**< Strides */
    void* inputs[HF_TEOP_MAX_INPUTS];           /**< Input tensors (invalid entries must be set to NULL) */
    HfConstantValue consts[HF_TEOP_MAX_CONSTS]; /**< Input constants (must be correct dtype) */
    HfTeopBytecode ops[HF_TEOP_MAX_OPS];        /**< Operations to perform */
    /** Padding to 512 bytes */
    uint32_t pad_[512/4 - (
        4 +
        2*HF_TEOP_MAX_DIMS +
        2*(HF_TEOP_MAX_INPUTS + HF_TEOP_MAX_CONSTS) +
        HF_TEOP_MAX_OPS
    )];
}) HfTensorElementOpsExpr;

/** Get the size of a dtype */
static inline size_t hf_dtype_byte_size(uint32_t dtype) {
    return 1 << (dtype & 0xf);
}

/** Get an array of available devices */
HOTFISH_PUBLIC int hf_available_devices(const HfDevice** out_devices, int* out_count);
/** Increase reference count on tensor */
HOTFISH_PUBLIC int hf_tensor_inc_ref(HfTensor* t);
/** Decrease reference count on tensor */
HOTFISH_PUBLIC int hf_tensor_dec_ref(HfTensor* t);

/** Deleter callback type */
typedef void (*HfTensorDeleter)(void* context, void* data);

/** Allocate a new tensor */
HOTFISH_PUBLIC int hf_tensor_alloc(HfTensor** out, const HfTensorDescriptor* desc);

/** Get the device that holds a tensor */
HOTFISH_PUBLIC int hf_tensor_device(HfTensor* t, HfDevice* out);

/** Get the tensor's descriptor */
HOTFISH_PUBLIC int hf_tensor_descriptor(HfTensor* t, const HfTensorDescriptor** out);

/** Set the contents of the tensor to zero */
HOTFISH_PUBLIC int hf_tensor_zero(HfTensor* t);

/** Copy tensor data into a dense CPU array */
HOTFISH_PUBLIC int hf_tensor_get_data(HfTensor*t, void* out, const size_t out_max);

/** Set tensor data */
HOTFISH_PUBLIC int hf_tensor_set_data(HfTensor* t, const void* data);

/** Slice a tensor
 * 
 * The `slices` parameter must be an array of length equal to the tensor dimension.
 * On success, this function increments the reference count of `t`.
 * The return tensor `out` is a non-owning view into `t`'s storage. When `out` is
 * destroyed, the reference count of `t` is decremented.
 */
HOTFISH_PUBLIC int hf_tensor_slice(HfTensor* t, HfTensorSlice* slices, HfTensor** out);

/** Broadcast a tensor
 * 
 * Uses the numpy broadcasting rules. The `shape` parameter must be an array of size `new_dim`. On success,
 * this function increments the reference count of `t`. The return tensor `out` is a non-owning view into
 * `t`'s storage. When `out` is destroyed, the reference count of `t` is decremented.
 */
HOTFISH_PUBLIC int hf_tensor_broadcast(HfTensor* t, const uint32_t* shape, size_t new_dim, HfTensor** out);

/** Reshape a tensor
 *
 * The `shape` parameter must be an array of size `new_dim`, and the product of the new shape must equal
 * the product of the current shape (i.e. the number of elements is preserved). On success, this function
 * increments the reference count of `t`. The return tensor `out` is a non-owning view into `t`'s storage.
 * When `out` is destroyed, the reference count of `t` is decremented.
 */
HOTFISH_PUBLIC int hf_tensor_reshape(HfTensor* t, const uint32_t* shape, size_t new_dim, HfTensor** out);

/** Construct a tensor from a non-owned buffer */
HOTFISH_PUBLIC int hf_tensor_from_buffer(
    HfTensor** out,
    const HfTensorDescriptor* desc,
    void* data,
    size_t byte_offset,
    size_t byte_size,
    HfTensorDeleter deleter,
    void* deleter_ctx);

/** Get a buffer for a tensor */
HOTFISH_PUBLIC int hf_tensor_to_buffer(
    HfTensor* t,
    HfTensorDescriptor* out_desc,
    void** out_data,
    size_t* out_byte_offset,
    size_t* out_byte_size);

struct DLManagedTensorVersioned;
struct DLManagedTensor;

/** Take ownership of a DLManagedTensor and wrap it as an HfTensor */
HOTFISH_PUBLIC int hf_tensor_from_dlpack(struct DLManagedTensorVersioned* managed, HfTensor** out);
/** Export HfTensor as DLManagedTensor */
HOTFISH_PUBLIC int hf_tensor_to_dlpack(HfTensor* t, struct DLManagedTensorVersioned** out);
/** Take ownership of a DLManagedTensor and wrap it as an HfTensor */
HOTFISH_PUBLIC int hf_tensor_from_dlpack_legacy(struct DLManagedTensor* managed, HfTensor** out);
/** Export HfTensor as DLManagedTensor */
HOTFISH_PUBLIC int hf_tensor_to_dlpack_legacy(HfTensor* t, struct DLManagedTensor** out);

/** Convenience function to pass a reference to a tensor as a function argument */
static inline HfTensorElementOpsExpr hf_tensor_arg(HfTensor* t) {
    int i;
    HfTensorElementOpsExpr r;
    const HfTensorDescriptor* d;
    r.nops = 0; /* passing nops = 0 will provoke an error in physics functions */
    if (hf_tensor_descriptor(t, &d) != HF_STATUS_OK) return r;
    r.dtype = d->dtype;
    r.numels = 1;
    r.ndim = d->ndim;
    if (r.ndim > HF_TEOP_MAX_DIMS) return r;
    for (i = 0; i < r.ndim; ++ i) {
        r.shape[i] = d->shape[i];
        r.strides[i] = d->strides[i];
        r.numels *= d->shape[i];
    }
    r.inputs[0] = t;
    r.nops = 1;
    r.ops[0].opcode.op = HF_TEOP_LOAD;
    r.ops[0].opcode.flags = HF_TEOP_ARG1_INPUT;
    r.ops[0].opcode.arg1 = 0;
    r.ops[0].opcode.arg2 = 0;
    return r;
}

#ifdef __cplusplus
} // extern "C"
#endif

#endif  // INC_HOTFISH_PHYSICS_TENSOR_H
