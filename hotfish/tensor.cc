// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE

#include <dlpack/dlpack.h>

#include <algorithm>
#include <hotfish/platform.hpp>

#include "debug.hpp"
#include "tensor_common.hpp"

HOTFISH_LOCAL const AvailableDevices& availableDevices() {
    static AvailableDevices dl{};
    if (dl.devices.size() == 0) {
        dl.managers.emplace_back(createTensorCpuManager());
#ifdef BUILDING_HOTFISH_CUDA_SUPPORT
        for (auto&& m : createTensorCudaManagers()) dl.managers.emplace_back(std::move(m));
#endif
        std::sort(dl.managers.begin(), dl.managers.end(), [](const TensorManagerPtr& a, const TensorManagerPtr& b) {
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
        if (m->device.device_type == dev.device_type && m->device.device_index == dev.device_index) return m.get();
    return nullptr;
}

static HfTensor* alloc_tensor_obj(int ndim, bool strides) {
    size_t bytes = sizeof(HfTensor);
    bytes += ndim * sizeof(uint32_t);
    if (strides) bytes += ndim * sizeof(uint32_t);
    auto* data = static_cast<char*>(std::malloc(bytes));
    if (!data)
        return nullptr;
    auto* t = std::construct_at(reinterpret_cast<HfTensor*>(data));
    t->descriptor.ndim = ndim;
    t->descriptor.shape = (uint32_t*)(data + sizeof(HfTensor));
    t->descriptor.strides = strides ? t->descriptor.shape + ndim : nullptr;
    return t;
}

static HfTensor* alloc_tensor_with_desc(const HfTensorDescriptor* desc) {
    // expects: ndim = 0 or shape != null
    auto t = alloc_tensor_obj(desc->ndim, true);
    if (!t) return nullptr;
    t->descriptor.device = desc->device;
    t->descriptor.dtype = desc->dtype;
    t->descriptor.layout = desc->layout;
    t->descriptor.ndim = desc->ndim;
    size_t dts = hf_dtype_byte_size(desc->dtype);
    size_t stride = 1;
    for (int i = desc->ndim - 1; i >= 0; --i) {
        t->descriptor.shape[i] = desc->shape[i];
        if (desc->strides)
            t->descriptor.strides[i] = desc->strides[i];
        else
            t->descriptor.strides[i] = stride;
        stride *= desc->shape[i];
    }
    t->numel = stride;
    return t;
}

static uint32_t dl_to_hf_dtype(const DLDataType& dt) {
    if (dt.lanes != 1) return -1u;
    uint32_t type = 0;
    switch (dt.code) {
        case kDLFloat:
            type = HF_FLOAT8_E4M3;
            break;
        case kDLInt:
            type = HF_INT8;
            break;
        case kDLBool:
            type = HF_UINT8;
            break;
        case kDLUInt:
            type = HF_UINT8;
            break;
        default:
            return -1u;
    }
    switch (dt.bits) {
        case 8:
            break;
        case 16:
            type += 1;
            break;
        case 32:
            type += 2;
            break;
        case 64:
            type += 3;
            break;
        default:
            return -1u;
    }
    return type;
}

static DLDataType hf_to_dl_dtype(uint32_t dt) {
    DLDataType out{};
    switch (dt >> 8) {
        default:
        case 0:
            out.code = kDLFloat;
            break;
        case 1:
            out.code = kDLInt;
            break;
        case 2:
            out.code = kDLUInt;
            break;
    }
    out.bits = 8 << (dt & 0xf);
    out.lanes = 1;
    return out;
}

static HfDevice dl_to_hf_device(const DLDevice& dev) {
    HfDevice out{};
    /* we deliberately keep these compatible */
    out.device_type = dev.device_type;
    out.device_index = dev.device_id;
    return out;
}

static DLDevice hf_to_dl_device(const HfDevice& dev) {
    DLDevice out{};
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

    HfTensor* t = alloc_tensor_obj(dl.ndim, true);
    if (!t) return HF_STATUS_ERROR;
    t->descriptor.device = hf_device;
    t->descriptor.dtype = hf_dt;
    t->descriptor.layout = HF_DENSE;
    uint32_t stride = 1;
    for (int i = dl.ndim - 1; i >= 0; --i) {
        t->descriptor.shape[i] = (uint32_t)dl.shape[i];
        if (dl.strides)
            t->descriptor.strides[i] = (uint32_t)dl.strides[i];
        else
            t->descriptor.strides[i] = stride;
        if (t->descriptor.strides[i] != stride)
            t->descriptor.layout = HF_VIEW;
        stride *= t->descriptor.shape[i];
    }

    t->storage.data = dl.data;
    t->storage.byte_offset = byte_offset;
    t->storage.byte_size = byte_size;
    // We adopt ownership: call managed->deleter when tensor dies.
    t->storage.deleter = [](void* ctx, void*) {
        auto* m = static_cast<ManagedTensor*>(ctx);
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
    alloc_size += 2 * dimarr_size;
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
    for (int i = 0; i < dl.ndim; ++i) {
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

template <typename Shape>
inline static uint32_t totalDim(const Shape& shape) {
    uint32_t t = 1;
    for (auto d : shape) t *= d;
    return t;
}

namespace hotfish::physics {

Tensor::Tensor(HfTensor* handle) : h(handle) {
    if (h) {
        dev = h->descriptor.device;
        dt = h->descriptor.dtype;
        s.reserve(h->descriptor.ndim);
        for (int i = 0; i < h->descriptor.ndim; ++i) s.push_back(h->descriptor.shape[i]);
    }
}

std::size_t Tensor::numel() const {
    return h->numel;
}

void Tensor::compute(Tensor& out) const {
    // TODO: validate size of expression against limits
    HfTensorElementOpsExpr expr {};
    expr.dtype = dt;
    expr.nops = ops.size();
    expr.numels = totalDim(s);
    expr.ndim = s.size();
    uint32_t stride = 1;
    for (int i = s.size() - 1; i >= 0; --i) {
        expr.shape[i] = s[i];
        expr.strides[i] = stride;
        stride *= s[i];
    }
    for (int i = 0; i < inputs.size(); ++i) expr.inputs[i] = inputs[i];
    for (int i = 0; i < consts.size(); ++i) expr.consts[i] = consts[i];
    for (int i = 0; i < expr.nops; ++i) expr.ops[i].opcode = ops[i];
    out.h->manager->teop(out.h, expr);
}

}  // namespace hotfish::physics

extern "C" {

HOTFISH_PUBLIC int hf_available_devices(const HfDevice** out_devices, int* out_count) {
    auto& ad = availableDevices();
    *out_devices = ad.devices.data();
    *out_count = ad.devices.size();
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_alloc(HfTensor** out, const HfTensorDescriptor* desc) {
    if (!out || !desc) return HF_STATUS_BAD_ARG;
    if (desc->ndim > HF_TENSOR_MAX_DIMS) return HF_STATUS_UNSUPPORTED;
    auto mgr = findManager(desc->device);
    if (!mgr) return HF_STATUS_UNSUPPORTED;
    auto t = alloc_tensor_with_desc(desc);
    if (!t) return HF_STATUS_ERROR;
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
        if (t->manager) t->manager->release(t);
        if (t->storage.deleter && t->storage.data) t->storage.deleter(t->storage.deleter_ctx, t->storage.data);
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

HOTFISH_PUBLIC int hf_tensor_from_buffer(HfTensor** out, const HfTensorDescriptor* desc, void* data, size_t byte_offset,
                                         size_t byte_size, HfTensorDeleter deleter, void* deleter_ctx) {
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

HOTFISH_PUBLIC int hf_tensor_to_buffer(HfTensor* t, HfTensorDescriptor* out_desc, void** out_data,
                                       size_t* out_byte_offset, size_t* out_byte_size) {
    if (!t || !out_data || !out_byte_offset || !out_byte_offset || !out_desc) return HF_STATUS_BAD_ARG;
    if (t->descriptor.layout != HF_DENSE) return HF_STATUS_UNSUPPORTED;
    if (t->descriptor.device.device_type != HF_DEVICE_CPU) return HF_STATUS_UNSUPPORTED;
    *out_data = t->storage.data;
    *out_byte_offset = t->storage.byte_offset;
    *out_byte_size = t->storage.byte_size;
    *out_desc = t->descriptor;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_from_dlpack_legacy(DLManagedTensor* managed, HfTensor** out) {
    return fromDLPack(managed, out);
}

HOTFISH_PUBLIC int hf_tensor_to_dlpack_legacy(HfTensor* t, DLManagedTensor** out) { return toDLPack(t, out); }

HOTFISH_PUBLIC int hf_tensor_from_dlpack(DLManagedTensorVersioned* managed, HfTensor** out) {
    if (!managed || !out) return HF_STATUS_BAD_ARG;
    if (managed->version.major != DLPACK_MAJOR_VERSION) return HF_STATUS_UNSUPPORTED;
    return fromDLPack(managed, out);
}

HOTFISH_PUBLIC int hf_tensor_to_dlpack(HfTensor* t, DLManagedTensorVersioned** out) {
    if (!t || !out) return HF_STATUS_BAD_ARG;
    int code = toDLPack(t, out);
    if (code != HF_STATUS_OK) return code;
    (*out)->version.major = DLPACK_MAJOR_VERSION;
    (*out)->version.minor = DLPACK_MINOR_VERSION;
    (*out)->flags = 0;
    return code;
}

HOTFISH_PUBLIC int hf_tensor_zero(HfTensor* t) {
    if (!t) return HF_STATUS_BAD_ARG;
    try {
        t->manager->zero(t);
    } catch (...) {
        return HF_STATUS_ERROR;
    }
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_get_data(HfTensor* t, void* out, const size_t out_max) {
    if (!t) return HF_STATUS_BAD_ARG;
    try {
        t->manager->getData(t, out, out_max);
    } catch (...) {
        return HF_STATUS_ERROR;
    }
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_set_data(HfTensor* t, const void* data) {
    if (!t) return HF_STATUS_BAD_ARG;
    try {
        t->manager->setData(t, data);
    } catch (...) {
        return HF_STATUS_ERROR;
    }
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_slice(HfTensor* t, HfTensorSlice* slices, HfTensor** out) {
    if (!t || !slices || !out) return HF_STATUS_BAD_ARG;
    if (t->descriptor.layout != HF_DENSE && t->descriptor.layout != HF_VIEW) return HF_STATUS_BAD_ARG;

    const uint32_t ndim = t->descriptor.ndim;
    uint32_t new_ndim = 0;
    for (uint32_t i = 0; i < ndim; ++i)
        if (!slices[i].collapse) ++new_ndim;

    HfTensor* nt = alloc_tensor_obj(new_ndim, true);
    if (!nt) return HF_STATUS_ERROR;
    nt->descriptor.device = t->descriptor.device;
    nt->descriptor.dtype = t->descriptor.dtype;
    nt->descriptor.layout = HF_VIEW;
    nt->manager = t->manager;

    std::vector<uint32_t> base_strides(ndim);
    if (t->descriptor.strides) {
        for (uint32_t i = 0; i < ndim; ++i) base_strides[i] = t->descriptor.strides[i];
    } else {
        uint32_t stride = 1;
        for (int i = (int)ndim - 1; i >= 0; --i) {
            base_strides[i] = stride;
            stride *= t->descriptor.shape[i];
        }
    }

    uint64_t elem_offset = 0;
    uint32_t od = 0;
    for (uint32_t i = 0; i < ndim; ++i) {
        const auto& s = slices[i];
        const uint32_t bs = base_strides[i];
        elem_offset += uint64_t(s.start) * bs;
        if (s.collapse) continue;
        nt->descriptor.shape[od] = s.count;
        nt->descriptor.strides[od] = bs * s.stride;
        ++od;
    }

    const size_t elem_size = hf_dtype_byte_size(t->descriptor.dtype);
    const size_t byte_offset = size_t(t->storage.byte_offset) + elem_offset * elem_size;
    nt->storage.data = t->storage.data;
    nt->storage.byte_offset = byte_offset;
    const size_t diff = byte_offset - size_t(t->storage.byte_offset);
    const size_t parent_size = t->storage.byte_size;
    nt->storage.byte_size = diff < parent_size ? uint32_t(parent_size - diff) : 0;
    hf_tensor_inc_ref(t);
    nt->storage.deleter_ctx = t;
    nt->storage.deleter = [](void* ctx, void*) { hf_tensor_dec_ref(static_cast<HfTensor*>(ctx)); };

    size_t numel = 1;
    for (uint32_t i = 0; i < new_ndim; ++i) numel *= nt->descriptor.shape[i];
    nt->numel = numel;

    *out = nt;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_broadcast(HfTensor* t, const uint32_t* shape, size_t new_dim, HfTensor** out) {
    if (!t || !out || (!shape && new_dim > 0)) return HF_STATUS_BAD_ARG;
    if (t->descriptor.layout != HF_DENSE && t->descriptor.layout != HF_VIEW) return HF_STATUS_BAD_ARG;

    const uint32_t old_ndim = t->descriptor.ndim;
    if (new_dim < old_ndim) return HF_STATUS_BAD_ARG;

    HfTensor* nt = alloc_tensor_obj((int)new_dim, true);
    if (!nt) return HF_STATUS_ERROR;
    nt->descriptor.device = t->descriptor.device;
    nt->descriptor.dtype = t->descriptor.dtype;
    nt->descriptor.layout = HF_VIEW;
    nt->manager = t->manager;

    const std::size_t lead = new_dim - old_ndim;
    for (std::size_t i = 0; i < new_dim; ++i) nt->descriptor.shape[i] = shape[i];

    for (std::size_t i = 0; i < new_dim; ++i) {
        if (i < lead) {
            nt->descriptor.strides[i] = 0;
            continue;
        }
        const std::size_t oi = i - lead;
        const uint32_t os = t->descriptor.shape[oi];
        const uint32_t ns = shape[i];
        if (os == ns) {
            nt->descriptor.strides[i] = t->descriptor.strides[oi];
        } else if (os == 1) {
            nt->descriptor.strides[i] = 0;
        } else {
            std::free(nt);
            return HF_STATUS_BAD_ARG;
        }
    }

    nt->storage.data = t->storage.data;
    nt->storage.byte_offset = t->storage.byte_offset;
    nt->storage.byte_size = t->storage.byte_size;
    hf_tensor_inc_ref(t);
    nt->storage.deleter_ctx = t;
    nt->storage.deleter = [](void* ctx, void*) { hf_tensor_dec_ref(static_cast<HfTensor*>(ctx)); };

    std::size_t numel = 1;
    for (std::size_t i = 0; i < new_dim; ++i) numel *= nt->descriptor.shape[i];
    nt->numel = numel;

    *out = nt;
    return HF_STATUS_OK;
}

HOTFISH_PUBLIC int hf_tensor_reshape(HfTensor* t, const uint32_t* shape, size_t new_dim, HfTensor** out) {
    if (!t || !out || (!shape && new_dim > 0)) return HF_STATUS_BAD_ARG;
    if (t->descriptor.layout != HF_DENSE && t->descriptor.layout != HF_VIEW) return HF_STATUS_BAD_ARG;

    std::size_t new_numel = 1;
    for (std::size_t i = 0; i < new_dim; ++i) new_numel *= shape[i];
    if (new_numel != t->numel) return HF_STATUS_BAD_ARG;

    const uint32_t old_ndim = t->descriptor.ndim;
    std::vector<uint32_t> base_strides(old_ndim);
    if (t->descriptor.strides) {
        for (uint32_t i = 0; i < old_ndim; ++i) base_strides[i] = t->descriptor.strides[i];
    } else {
        uint32_t stride = 1;
        for (int i = (int)old_ndim - 1; i >= 0; --i) {
            base_strides[i] = stride;
            stride *= t->descriptor.shape[i];
        }
    }

    std::size_t expected = 1;
    for (int i = (int)old_ndim - 1; i >= 0; --i) {
        const uint32_t dim = t->descriptor.shape[i];
        if (dim > 1 && base_strides[i] != expected) return HF_STATUS_BAD_ARG;
        expected *= dim;
    }

    HfTensor* nt = alloc_tensor_obj((int)new_dim, true);
    if (!nt) return HF_STATUS_ERROR;
    nt->descriptor.device = t->descriptor.device;
    nt->descriptor.dtype = t->descriptor.dtype;
    nt->descriptor.layout = HF_VIEW;
    nt->manager = t->manager;

    for (std::size_t i = 0; i < new_dim; ++i) nt->descriptor.shape[i] = shape[i];
    std::size_t stride = 1;
    for (int i = (int)new_dim - 1; i >= 0; --i) {
        nt->descriptor.strides[i] = (uint32_t)stride;
        stride *= nt->descriptor.shape[i];
    }

    nt->storage.data = t->storage.data;
    nt->storage.byte_offset = t->storage.byte_offset;
    nt->storage.byte_size = t->storage.byte_size;
    hf_tensor_inc_ref(t);
    nt->storage.deleter_ctx = t;
    nt->storage.deleter = [](void* ctx, void*) { hf_tensor_dec_ref(static_cast<HfTensor*>(ctx)); };

    nt->numel = new_numel;
    *out = nt;
    return HF_STATUS_OK;
}

}  // extern "C"
