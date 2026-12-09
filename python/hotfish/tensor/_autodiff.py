# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from threading import Lock

from .. import DType
from .._hotfish.tensor import Tensor, compile, input, vjp


class _Invocation:
    def __init__(self, device, inputs, outputs):
        import numpy as np

        self.device = device
        self.program = compile(device, inputs, outputs)
        self.inputs = [None if expr.is_parameter else self._storage(expr) for expr in inputs]
        self.outputs = [self._storage(expr) for expr in outputs]
        self.output_views = [storage.view for storage in self.outputs]
        self.input_specs = [(tuple(expr.shape), np.dtype(expr.dtype.name)) for expr in inputs]
        self.output_specs = [(tuple(expr.shape), np.dtype(expr.dtype.name)) for expr in outputs]
        self.lock = Lock()

    def _storage(self, expr):
        return Tensor(self.device, expr.shape, dtype=expr.dtype, host_visible=True)

    def __call__(self, *arrays):
        import numpy as np

        if len(arrays) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} Hotfish arguments, got {len(arrays)}")
        with self.lock:
            bindings = []
            for array, (shape, dtype), storage in zip(arrays, self.input_specs, self.inputs):
                if array.shape != shape or array.dtype != dtype:
                    raise ValueError(f"expected Hotfish input with shape {shape} and dtype {dtype}")
                if storage is None:
                    bindings.append(float(array))
                else:
                    view = storage.view
                    view.buffer.set_data(view.offset, np.ascontiguousarray(array))
                    bindings.append(view)
            self.program.run(self.device, bindings, self.output_views)
            return tuple(np.frombuffer(view.buffer.get_data(view.offset, view.byte_size), dtype)
                         .copy().reshape(shape) for view, (shape, dtype) in zip(self.output_views, self.output_specs))


class _DifferentiableProgram:
    def __init__(self, device, inputs, outputs):
        inputs, outputs = tuple(inputs), tuple(outputs)
        if not inputs or not outputs or any(expr.dtype != DType.float32 for expr in outputs):
            raise ValueError("a differentiable Hotfish program needs inputs and float32 outputs")
        self.forward = _Invocation(device, inputs, outputs)
        self.targets = [index for index, expr in enumerate(inputs) if expr.dtype == DType.float32]
        self.backward = None
        if self.targets:
            names = {expr.name for expr in inputs}
            prefix = "@hotfish/cotangent/"
            while any(name.startswith(prefix) for name in names):
                prefix = "@" + prefix
            cotangents = tuple(input(f"{prefix}{i}", expr.shape) for i, expr in enumerate(outputs))
            gradients = vjp(outputs, [inputs[index] for index in self.targets], cotangents)
            self.backward = _Invocation(device, inputs + cotangents, gradients)

    def expand_gradients(self, gradients):
        result = [None] * len(self.forward.inputs)
        for index, gradient in zip(self.targets, gradients):
            result[index] = gradient
        return tuple(result)


def as_torch(device, inputs, outputs):
    """Compile a Hotfish expression program as a first-order PyTorch callable."""
    import torch
    from torch.autograd.function import once_differentiable

    program = _DifferentiableProgram(device, inputs, outputs)

    class HotfishFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            if not args or any(arg.device != args[0].device for arg in args):
                raise ValueError("Hotfish PyTorch arguments must be on one device")
            result = program.forward(*(arg.detach().cpu().numpy() for arg in args))
            ctx.save_for_backward(*args)
            tensors = tuple(torch.from_numpy(array).to(args[0].device) for array in result)
            return tensors[0] if len(tensors) == 1 else tensors

        @staticmethod
        @once_differentiable
        def backward(ctx, *cotangents):
            args = ctx.saved_tensors
            arrays = (arg.detach().cpu().numpy() for arg in (*args, *cotangents))
            gradients = program.backward(*arrays)
            return program.expand_gradients(torch.from_numpy(array).to(args[0].device) for array in gradients)

    return HotfishFunction.apply


def as_tensorflow(device, inputs, outputs):
    """Compile a Hotfish expression program as a first-order TensorFlow callable."""
    import tensorflow as tf

    program = _DifferentiableProgram(device, inputs, outputs)

    def invoke(execution, args):
        specs = execution.input_specs
        if len(args) != len(specs):
            raise ValueError(f"expected {len(specs)} Hotfish arguments, got {len(args)}")
        args = [tf.ensure_shape(arg, shape) for arg, (shape, _) in zip(args, specs)]
        results = tf.numpy_function(execution, args, [tf.as_dtype(dtype) for _, dtype in execution.output_specs])
        for result, (shape, _) in zip(results, execution.output_specs):
            result.set_shape(shape)
        return tuple(results)

    @tf.custom_gradient
    def hotfish_function(*args):
        result = invoke(program.forward, args)

        def backward(*cotangents):
            if program.backward is None:
                return (None,) * len(args)
            seeds = tuple(tf.zeros_like(out) if g is None else g for out, g in zip(result, cotangents))
            gradients = invoke(program.backward, (*args, *seeds))
            return program.expand_gradients(gradients)

        return (result[0] if len(result) == 1 else result), backward

    return hotfish_function
