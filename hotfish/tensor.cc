#define HOTFISH_SAUCE

#include <algorithm>
#include <dlpack/dlpack.h>
#include <hotfish/platform.hpp>
#include "tensor_common.hpp"
#include "debug.hpp"

HOTFISH_LOCAL const AvailableDevices& availableDevices() {
    static AvailableDevices dl {};
    if (dl.devices.size() == 0) {
        hotfish::Diagnostics::enable(std::cerr);
        dl.managers.emplace_back(createTensorCpuManager());
#ifdef BUILDING_HOTFISH_CUDA_SUPPORT
        for (auto&& m : createTensorCudaManagers())
            dl.managers.emplace_back(std::move(m));
#endif
        std::sort(dl.managers.begin(), dl.managers.end(),
            [](const TensorManagerPtr& a, const TensorManagerPtr& b) {
                return a->computeScore() > b->computeScore();
            });
        for (auto& m : dl.managers) {
            hf_dbg("tensor", "detected device '{0}' with compute score {1}", m->name(), m->computeScore());
            dl.devices.emplace_back(m->device);
        }
    }
    return dl;
}

TensorManager* findManager(const HfDevice& dev) {
    auto& ad = availableDevices();
    for (auto& m : ad.managers)
        if (m->device.device_type == dev.device_type &&
            m->device.device_index == dev.device_index)
            return m.get();
    return nullptr;
}

static HfTensor* alloc_tensor_obj(int ndim, bool strides) {
    size_t bytes = sizeof(HfTensor);
    bytes += ndim * sizeof(uint32_t);
    if (strides) bytes += ndim * sizeof(uint32_t);
    char* data = (char*)std::malloc(bytes);
    HfTensor* t = (HfTensor*)data;
    t->refcount = 1;
    t->descriptor.ndim = ndim;
    t->descriptor.shape = (uint32_t*)(data + sizeof(HfTensor));
    t->descriptor.strides = strides ? t->descriptor.shape + ndim : nullptr;
    return t;
}

static HfTensor* alloc_tensor_with_desc(const HfTensorDescriptor* desc) {
    // expects: ndim = 0 or shape != null
    auto t = alloc_tensor_obj(desc->ndim, true);
    t->descriptor.device = desc->device;
    t->descriptor.dtype = desc->dtype;
    t->descriptor.layout = desc->layout;
    t->descriptor.ndim = desc->ndim;
    size_t dts = hf_dtype_byte_size(desc->dtype);
    size_t stride = 1;
    for (int i = desc->ndim - 1; i >= 0; --i) {
        t->descriptor.shape[i] = desc->shape[i];
        if (desc->strides) {
            t->descriptor.strides[i] = desc->strides[i];
        } else {
            t->descriptor.strides[i] = stride;
            stride *= desc->shape[i];
        }
    }
    return t;
}

static uint32_t dl_to_hf_dtype(const DLDataType& dt) {
    if (dt.lanes != 1) return -1u;
    uint32_t type = 0;
    switch (dt.code) {
        case kDLFloat: type = HF_FLOAT8; break;
        case kDLInt:   type = HF_INT8; break;
        case kDLBool:
        case kDLUInt:  type = HF_UINT8; break;
        default: return -1u;
    }
    switch (dt.bits) {
        case 8: break;
        case 16: type += 1; break;
        case 32: type += 2; break;
        case 64: type += 3; break;
        default: return -1u;
    }
    return type;
}

static DLDataType hf_to_dl_dtype(uint32_t dt) {
    DLDataType out{};
    switch (dt >> 8) {
        default:
        case 0: out.code = kDLFloat; break;
        case 1: out.code = kDLInt; break;
        case 2: out.code = kDLUInt; break;
    }
    out.bits = 8 << (dt & 0xf);
    out.lanes = 1;
    return out;
}

static HfDevice dl_to_hf_device(const DLDevice& dev) {
    HfDevice out {};
    /* we deliberately keep these compatible */
    out.device_type = dev.device_type;
    out.device_index = dev.device_id;
    return out;
}

static DLDevice hf_to_dl_device(const HfDevice& dev) {
    DLDevice out {};
    out.device_type = (DLDeviceType)dev.device_type;
    out.device_id = dev.device_index;
    return out;
}

template <typename ManagedTensor>
static int fromDLPack(ManagedTensor* managed, HfTensor** out) {
    if (!managed || !out) return HF_STATUS_BAD_ARG;

    const DLTensor& dl = managed->dl_tensor;
    uint32_t hf_dt = dl_to_hf_dtype(dl.dtype);
    if (hf_dt == -1u) return HF_STATUS_UNSUPPORTED;
    HfDevice hf_device = dl_to_hf_device(dl.device);
    if (hf_device.device_type == -1u) return HF_STATUS_UNSUPPORTED;

    // We keep pointer & size from dl; note: byte_offset is in bytes.
    uint64_t elem_size = (dl.dtype.bits / 8) * dl.dtype.lanes;
    uint64_t byte_offset = (uint64_t)dl.byte_offset;
    uint64_t byte_size = elem_size;  // minimal; you may want to compute full span

    HfTensor* t = alloc_tensor_obj(dl.ndim, dl.strides);
    if (!t) return HF_STATUS_ERROR;
    t->descriptor.device = hf_device;
    t->descriptor.dtype = hf_dt;
    for (int i = 0; i < dl.ndim; ++ i) {
        t->descriptor.shape[i] = (uint32_t)dl.shape[i];
        if (dl.strides)
            t->descriptor.strides[i] = (uint32_t)dl.strides[i];
    }

    t->storage.data = dl.data;
    t->storage.byte_offset = byte_offset;
    t->storage.byte_size = byte_size;
    // We adopt ownership: call managed->deleter when tensor dies.
    t->storage.deleter = [](void* ctx, void* data) {
        DLManagedTensor* m = static_cast<DLManagedTensor*>(ctx);
        if (m->deleter) m->deleter(m);
    };
    t->storage.deleter_ctx = managed;

    *out = t;
    return HF_STATUS_OK;
}

template <typename ManagedTensor>
static int toDLPack(HfTensor* t, ManagedTensor** out) {
    if (!t || !out) return HF_STATUS_BAD_ARG;

    size_t alloc_size = sizeof(ManagedTensor);
    size_t dimarr_size = t->descriptor.ndim * sizeof(int64_t);
    alloc_size += 2 *dimarr_size;
    auto m = (ManagedTensor*)std::malloc(alloc_size);
    if (!m) return HF_STATUS_ERROR;
    std::memset(m, 0, sizeof(ManagedTensor));
    int64_t* m_shape = (int64_t*)(m + 1);
    int64_t* m_strides = m_shape + t->descriptor.ndim;

    HfTensorDescriptor desc;
    void* data;
    uint64_t offset, size;
    int st = hf_tensor_to_buffer(t, &desc, &data, &offset, &size);
    if (st != HF_STATUS_OK) {
        std::free(m);
        return st;
    }

    DLTensor& dl = m->dl_tensor;
    dl.data = data;
    dl.device = hf_to_dl_device(desc.device);
    dl.ndim = desc.ndim;
    dl.dtype = hf_to_dl_dtype(desc.dtype);
    dl.shape = m_shape;
    dl.strides = m_strides;  // may be NULL
    dl.byte_offset = (uint64_t)offset;
    for (int i = 0; i < dl.ndim; ++ i) {
        m_shape[i] = desc.shape[i];
        m_strides[i] = desc.strides[i];
    }

    // Bump refcount so the HfTensor stays alive while the DLManagedTensor exists.
    hf_tensor_inc_ref(t);

    m->manager_ctx = t;
    m->deleter = [](ManagedTensor* self) {
        HfTensor* t = static_cast<HfTensor*>(self->manager_ctx);
        hf_tensor_dec_ref(t);
        std::free(self);
    };

    *out = m;
    return HF_STATUS_OK;
}


extern "C" {

HOTFISH_PUBLIC int hf_available_devices(const HfDevice** out_devices, int* out_count) {
    auto& ad = availableDevices();
    *out_devices = ad.devices.data();
    *out_count = ad.devices.size();
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_alloc(HfTensor** out, const HfTensorDescriptor* desc) {
    auto mgr = findManager(desc->device);
    if (!mgr) return HF_STATUS_UNSUPPORTED;
    auto t = alloc_tensor_with_desc(desc);
    *out = t;
    t->manager = mgr;
    if (!mgr->allocStorage(t)) {
        std::free(t);
        return HF_STATUS_ERROR;
    }
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_inc_ref(HfTensor* t) {
    if (!t) return HF_STATUS_BAD_ARG;
    t->refcount.fetch_add(1, std::memory_order_relaxed);
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_dec_ref(HfTensor* t) {
    if (!t) return HF_STATUS_BAD_ARG;
    if (t->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        if (t->storage.deleter && t->storage.data)
            t->storage.deleter(t->storage.deleter_ctx, t->storage.data);
        std::free(t);
    }
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_device(HfTensor* t, HfDevice* out) {
    if (!t || !out) return HF_STATUS_BAD_ARG;
    *out = t->descriptor.device;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_descriptor(HfTensor* t, const HfTensorDescriptor** out) {
    if (!t || !out) return HF_STATUS_BAD_ARG;
    *out = &t->descriptor;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_from_buffer(HfTensor** out, const HfTensorDescriptor* desc,
                          void* data, size_t byte_offset, size_t byte_size,
                          HfTensorDeleter deleter, void* deleter_ctx) {
    if (!desc || !out) return HF_STATUS_BAD_ARG;
    if (!data && byte_size > 0) return HF_STATUS_BAD_ARG;
    if (desc->ndim && !desc->shape) return HF_STATUS_BAD_ARG;
    HfTensor* t = alloc_tensor_with_desc(desc);
    if (!t) return HF_STATUS_ERROR;
    t->storage.data = data;
    t->storage.byte_offset = byte_offset;
    t->storage.byte_size = byte_size;
    t->storage.deleter = deleter;
    t->storage.deleter_ctx = deleter_ctx;
    *out = t;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_to_buffer(HfTensor* t, HfTensorDescriptor* out_desc,
                        void** out_data, size_t* out_byte_offset,
                        size_t* out_byte_size) {
    if (!t || !out_data || !out_byte_offset || !out_byte_offset || !out_desc)
        return HF_STATUS_BAD_ARG;
    if (t->descriptor.layout != HF_DENSE) return HF_STATUS_UNSUPPORTED;
    *out_data = t->storage.data;
    *out_byte_offset = t->storage.byte_offset;
    *out_byte_size = t->storage.byte_size;
    *out_desc = t->descriptor;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_from_dlpack_legacy(DLManagedTensor* managed, HfTensor** out) {
    return fromDLPack(managed, out);
}

HOTFISH_PUBLIC int hf_tensor_to_dlpack_legacy(HfTensor* t, DLManagedTensor** out) {
    return toDLPack(t, out);
}

HOTFISH_PUBLIC int hf_tensor_from_dlpack(DLManagedTensorVersioned* managed, HfTensor** out) {
    if (!managed || !out) return HF_STATUS_BAD_ARG;
    if (managed->version.major != DLPACK_MAJOR_VERSION)
        return HF_STATUS_UNSUPPORTED;
    return fromDLPack(managed, out);
}

HOTFISH_PUBLIC int hf_tensor_to_dlpack(HfTensor* t, DLManagedTensorVersioned** out) {
    int code = toDLPack(t, out);
    if (code != HF_STATUS_OK) return code;
    (*out)->version.major = DLPACK_MAJOR_VERSION;
    (*out)->version.minor = DLPACK_MINOR_VERSION;
    (*out)->flags = 0;
    return code;
}

HOTFISH_PUBLIC int hf_tensor_zero(HfTensor* t) {
    t->manager->zero(t);
    return HF_STATUS_OK;
}

int hf_squiggle(HfTensor* t) {
    std::vector<int> di(t->descriptor.ndim, 0);
    uint64_t k = 0;
    float* s = (float*)t->storage.data;
    next:
        *s = k;
        ++s;
        ++k;
        for (int i = di.size() - 1; i >= 0; ++ i) {
            if (++di[i] < t->descriptor.shape[i])
                goto next;
            di[i] = 0;
            k &= ~(0xf << ((di.size() - 1 - i)*8));
            k += 1 << ((di.size() - i)*8);
        }
    return 0;
}

}  // extern "C"
