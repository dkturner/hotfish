#ifndef INC_HOTFISH_PHYSICS_TENSOR_H
#define INC_HOTFISH_PHYSICS_TENSOR_H

/**
 * \file tensor.h
 * 
 * C99 header for interoperability with dlpack tensors (numpy, tensorflow, pytorch)
 */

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
#define HOTFISH_PUBLIC
#define HOTFISH_LOCAL
#endif
#endif
#endif /* not defined HOTFISH_PUBLIC */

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
struct HfDevice {
    uint32_t device_type;  /**< One of `HfDeviceType` */
    uint32_t device_index; /**< Device index (device-specific) */
};

/** Data types for tensor storage, compatible with hotfish::DType */
enum HfDType {
    HF_FLOAT8 = 0x00,   /**< 8-bit float */
    HF_FLOAT16 = 0x01,  /**< 16-bit float */
    HF_FLOAT32 = 0x02,  /**< 32-bit float */
    HF_FLOAT64 = 0x03,  /**< 64-bit float */
    HF_INT8 = 0x10,     /**< 8-bit signed */
    HF_INT16 = 0x11,    /**< 16-bit signed */
    HF_INT32 = 0x12,    /**< 32-bit signed */
    HF_INT64 = 0x13,    /**< 64-bit signed */
    HF_UINT8 = 0x20,    /**< 8-bit unsigned */
    HF_UINT16 = 0x21,   /**< 16-bit unsigned */
    HF_UINT32 = 0x22,   /**< 32-bit unsigned */
    HF_UINT64 = 0x23    /**< 64-bit unsigned */
};

/** Tensor data layout */
enum HfTensorLayout {
    HF_DENSE = 0,  /**< Dense arrays */
    HF_COO   = 1,  /**< cuSparse coordinate layout */
    HF_CSR   = 2,  /**< cuSparse compressed sparse row layout */
    HF_SELL  = 3,  /**< cuSparse Sliced Ellpack */
};

/** Tensor descriptor */
struct HfTensorDescriptor {
    HfDevice device;   /**< Device storing the tensor */
    uint32_t dtype;    /**< From the `HfDType` enumeration */
    uint32_t layout;   /**< From the `HfTensorLayout` enumeration */
    uint32_t ndim;     /**< Number of dimensions */
    uint32_t* shape;   /**< Shape array */
    uint32_t* strides; /**< Strides array, or nullptr if compact */
};

/** Tensor type (opaque) */
typedef struct HfTensor HfTensor;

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

HOTFISH_PUBLIC int hf_squiggle(HfTensor* t);

#ifdef __cplusplus
} // extern "C"
#endif

#endif  // INC_HOTFISH_PHYSICS_TENSOR_H
