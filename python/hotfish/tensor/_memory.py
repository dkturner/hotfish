# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from threading import Lock

from .. import DType
from .._hotfish.tensor import _cuda_allocator_library, _find_cuda_allocation, _import_cuda, _storage_buffer_alignment

_allocator = None
_allocator_lock = Lock()
_torch_dtypes = {name: getattr(DType, name)
                 for name in ("float16", "bfloat16", "float32", "uint8", "int32", "uint32")}


def _torch_allocator(torch):
    global _allocator
    with _allocator_lock:
        if _allocator is None:
            library = _cuda_allocator_library()
            if library is None:
                raise RuntimeError("this Hotfish build cannot allocate CUDA memory for PyTorch")
            _allocator = torch.cuda.memory.CUDAPluggableAllocator(library, "hotfish_cuda_malloc", "hotfish_cuda_free")
        return _allocator


def cuda_memory_pool():
    """Create a PyTorch memory pool whose tensors Hotfish can read and write in place.

    Allocate tensors inside ``with torch.cuda.use_mem_pool(pool):`` and pass them to :func:`from_torch`.
    The pool's memory comes from CUDA virtual memory that Vulkan can import, so no copies are made.
    """
    import torch

    return torch.cuda.MemPool(_torch_allocator(torch).allocator())


def from_torch(device, tensor):
    """Return a :class:`TensorView` that aliases a PyTorch CUDA tensor from :func:`cuda_memory_pool`.

    The view keeps the tensor alive and uses its shape and element strides. Programs that use the view
    read and write the tensor's memory directly. Enqueue PyTorch work inside
    ``with torch.cuda.stream(s), view.external_access(stream=s.cuda_stream):`` to order that stream
    with Vulkan. Keep the view alive through its last asynchronous use.
    """
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
        raise ValueError("from_torch needs a PyTorch CUDA tensor")
    dtype = _torch_dtypes.get(str(tensor.dtype).removeprefix("torch."))
    if dtype is None:
        raise ValueError(f"Hotfish tensors do not support {tensor.dtype}")
    if any(stride < 0 for stride in tensor.stride()):
        raise ValueError("from_torch needs non-negative strides")
    pointer = tensor.data_ptr()
    found = _find_cuda_allocation(pointer)
    if found is None:
        raise ValueError("the tensor was not allocated from hotfish.tensor.cuda_memory_pool(); "
                         "create it inside `with torch.cuda.use_mem_pool(pool):`")
    base, _, cuda_device, _ = found
    if cuda_device != tensor.device.index:
        raise ValueError("the tensor's CUDA device does not match its Hotfish allocation")
    alignment = _storage_buffer_alignment(device)
    if (pointer - base) % alignment:
        raise ValueError(f"the tensor's storage offset must be a multiple of {alignment} bytes; "
                         "slice views of pooled tensors may not meet the device's alignment")
    return _import_cuda(device, pointer, tuple(tensor.shape), tuple(tensor.stride()), dtype, owner=tensor)
