# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from math import prod
from threading import Lock
from weakref import WeakKeyDictionary

from .._hotfish.tensor import Tensor, TensorView, _storage_buffer_alignment


_device_locks = WeakKeyDictionary()
_device_locks_guard = Lock()
_item_bytes = {"float16": 2, "bfloat16": 2, "float32": 4, "uint8": 1, "int32": 4, "uint32": 4}


def item_bytes(dtype):
    try:
        return _item_bytes[dtype.name]
    except KeyError:
        raise ValueError(f"Hotfish tensors do not support {dtype.name}") from None


def static_shape(shape):
    """Replace named run-time extents with None, as TensorFlow spells unknown dimensions."""
    return tuple(None if isinstance(extent, str) else extent for extent in shape)


def is_dynamic(shape):
    return any(isinstance(extent, str) for extent in shape)


def resolve_extents(specs, values):
    """Bind each named extent in the declared shapes to the matching size of the supplied values."""
    extents = {}
    for (shape, _), value in zip(specs, values):
        actual = tuple(int(extent) for extent in value.shape)
        if len(actual) != len(shape):
            raise ValueError(f"expected a Hotfish argument with shape {shape}, got {actual}")
        for declared, size in zip(shape, actual):
            if isinstance(declared, str) and extents.setdefault(declared, size) != size:
                raise ValueError(f"extent {declared!r} is {extents[declared]} in one argument and {size} in another")
    return extents


def concrete_shape(shape, extents):
    try:
        return tuple(extents[extent] if isinstance(extent, str) else extent for extent in shape)
    except KeyError as error:
        raise ValueError(f"the arguments do not determine the extent {error.args[0]!r}") from None


def device_lock(device):
    # The Vulkan queue and command pool are shared by every bridge on this device.
    with _device_locks_guard:
        return _device_locks.setdefault(device, Lock())


class Storage:
    def __init__(self, device, shape, dtype, cuda_shared, *, steps=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.width = prod(shape)
        self.itemsize = item_bytes(dtype)
        self.steps = steps
        if steps is not None:
            # Storage-buffer alignments are powers of two at least as large as any element.
            alignment = max(4, _storage_buffer_alignment(device))
            row = self.width * self.itemsize
            self.pitch = ((row + alignment - 1) // alignment * alignment) // self.itemsize
            allocation = (steps, self.pitch)
        else:
            self.pitch = self.width
            allocation = shape
        self.tensor = Tensor(device, allocation, dtype=dtype, host_visible=not cuda_shared, cuda_shared=cuda_shared)
        self.view = self.tensor.view

    @property
    def logical_shape(self):
        return self.shape if self.steps is None else (self.steps, *self.shape)

    def slot(self, index):
        return TensorView(self.view.buffer, self.shape, offset=index * self.pitch * self.itemsize, dtype=self.dtype)

    def unpack(self, array):
        if self.steps is None:
            return array
        return array[:, :self.width].reshape(self.logical_shape)


def check_layout(value, shape, dtype):
    if tuple(value.shape) != shape or value.dtype != dtype:
        raise ValueError(f"expected Hotfish tensor with shape {shape} and dtype {dtype}")


class HostTransfer:
    cuda_shared = False

    @staticmethod
    def host_dtype(dtype):
        # NumPy carries the exact bfloat16 bits in a standard 16-bit dtype.
        return "int16" if dtype.name == "bfloat16" else dtype.name

    def write(self, storage, value):
        import numpy as np

        check_layout(value, storage.logical_shape, np.dtype(self.host_dtype(storage.dtype)))
        if storage.steps is not None and storage.pitch != storage.width:
            array = np.zeros((storage.steps, storage.pitch), dtype=value.dtype)
            array[:, :storage.width] = value.reshape((storage.steps, storage.width))
        else:
            array = np.ascontiguousarray(value)
        storage.view.buffer.set_data(0, array)

    def read(self, storage):
        import numpy as np

        data = storage.view.buffer.get_data(0, storage.view.byte_size)
        array = np.frombuffer(data, dtype=self.host_dtype(storage.dtype)).reshape(storage.view.shape)
        return storage.unpack(array).copy()


def cuda_index(device):
    sharing = device.cuda_sharing
    if sharing.device_index is None:
        raise ValueError(f"Hotfish CUDA sharing is unavailable ({sharing.unavailable_reason})")
    return sharing.device_index


class TorchTransfer:
    cuda_shared = True

    def __init__(self, device, torch):
        self.torch = torch
        self.device = torch.device("cuda", cuda_index(device))

    def write(self, storage, value):
        check_layout(value, storage.logical_shape, getattr(self.torch, storage.dtype.name))
        if value.device != self.device:
            raise ValueError(f"Hotfish CUDA inputs must be on {self.device}")
        stream = self.torch.cuda.current_stream(self.device)
        with storage.tensor.external_access(stream=stream.cuda_stream) as shared:
            storage.unpack(self.torch.from_dlpack(shared)).copy_(value.detach())

    def read(self, storage):
        stream = self.torch.cuda.current_stream(self.device)
        with storage.tensor.external_access(stream=stream.cuda_stream) as shared:
            return storage.unpack(self.torch.from_dlpack(shared)).clone(memory_format=self.torch.contiguous_format)


class TensorFlowTransfer:
    cuda_shared = True

    def __init__(self, device, tf):
        self.tf = tf
        self.device = f"/GPU:{cuda_index(device)}"

    def write(self, storage, value):
        check_layout(value, storage.logical_shape, self.tf.as_dtype(storage.dtype.name))
        # This export also orders the copy after TensorFlow's producer on its own stream.
        capsule = self.tf.experimental.dlpack.to_dlpack(value)
        with storage.tensor.external_access() as shared:
            shared._copy_cuda(capsule, storage.width * storage.itemsize, storage.steps or 1, True)

    def read(self, storage):
        tf = self.tf
        with tf.device(self.device):
            # The fresh TensorFlow allocation is initialized completely before it is returned.
            value = tf.raw_ops.Empty(shape=storage.logical_shape, dtype=tf.as_dtype(storage.dtype.name), init=False)
        capsule = tf.experimental.dlpack.to_dlpack(value)
        with storage.tensor.external_access() as shared:
            shared._copy_cuda(capsule, storage.width * storage.itemsize, storage.steps or 1, False)
        return value


def torch_inputs(transfer, values, specs=None):
    if not values or any(value.device != values[0].device for value in values):
        raise ValueError("Hotfish PyTorch arguments must be on one device")
    if transfer.cuda_shared:
        return values
    import torch

    if specs is not None:
        for value, (_, dtype) in zip(values, specs):
            expected = getattr(torch, dtype.name)
            if value.dtype != expected:
                raise ValueError(f"expected Hotfish tensor with dtype {expected}")
    host = [value.detach().cpu() for value in values]
    return tuple((value.contiguous().view(torch.int16) if value.dtype == torch.bfloat16 else value).numpy()
                 for value in host)


def torch_outputs(transfer, values, device, torch, specs=None):
    if transfer.cuda_shared:
        return tuple(values)
    host = tuple(torch.from_numpy(value) for value in values)
    if specs is not None:
        host = tuple(value.view(torch.bfloat16) if dtype.name == "bfloat16" else value
                     for value, (_, dtype) in zip(host, specs))
    return tuple(value.to(device) for value in host)


def tensorflow_call(tf, transfer, callback, args, outputs):
    dtypes = [tf.as_dtype(dtype.name) for _, dtype in outputs]
    if transfer.cuda_shared:
        if tf.executing_eagerly():
            results = callback(*args)
        else:
            with tf.device(transfer.device):
                results = tf.py_function(callback, args, dtypes)
    else:
        args = [tf.bitcast(arg, tf.int16) if arg.dtype == tf.bfloat16 else arg for arg in args]
        raw_dtypes = [tf.int16 if dtype == tf.bfloat16 else dtype for dtype in dtypes]
        results = tf.numpy_function(callback, args, raw_dtypes)
    if not isinstance(results, (list, tuple)):
        # TensorFlow returns a bare tensor rather than a list when there is one output.
        results = (results,)
    if not transfer.cuda_shared:
        results = tuple(tf.bitcast(result, dtype) if dtype == tf.bfloat16 else result
                        for result, dtype in zip(results, dtypes))
    for result, (shape, _) in zip(results, outputs):
        result.set_shape(static_shape(shape))
    return tuple(results)
