# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from .. import DType
from .._hotfish.tensor import compile, input, vjp
from ._transfer import (HostTransfer, Storage, TensorFlowTransfer, TorchTransfer, check_layout, device_lock,
                        tensorflow_call, torch_inputs, torch_outputs)


def auxiliary_inputs(inputs, outputs, prefix):
    names = {expr.name for expr in inputs}
    while any(name.startswith(prefix) for name in names):
        prefix = "@" + prefix
    return tuple(input(f"{prefix}{i}", expr.shape) for i, expr in enumerate(outputs))


class _Invocation:
    def __init__(self, device, inputs, outputs, transfer):
        self.device = device
        self.transfer = transfer
        self.lock = device_lock(device)
        with self.lock:
            self.program = compile(device, inputs, outputs)
            self.inputs = [None if expr.is_parameter else Storage(device, expr.shape, expr.dtype, transfer.cuda_shared)
                           for expr in inputs]
            self.outputs = [Storage(device, expr.shape, expr.dtype, transfer.cuda_shared) for expr in outputs]
        self.output_views = [storage.view for storage in self.outputs]
        self.input_specs = [(tuple(expr.shape), expr.dtype) for expr in inputs]
        self.output_specs = [(tuple(expr.shape), expr.dtype) for expr in outputs]

    def __call__(self, *arrays):
        if len(arrays) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} Hotfish arguments, got {len(arrays)}")
        with self.lock:
            bindings = []
            for array, (shape, dtype), storage in zip(arrays, self.input_specs, self.inputs):
                if storage is None:
                    import numpy as np

                    check_layout(array, shape, np.dtype(dtype.name))
                    bindings.append(float(array))
                else:
                    self.transfer.write(storage, array)
                    bindings.append(storage.view)
            self.program.run(self.device, bindings, self.output_views)
            return tuple(self.transfer.read(storage) for storage in self.outputs)


class _DifferentiableProgram:
    def __init__(self, device, inputs, outputs, transfer):
        inputs, outputs = tuple(inputs), tuple(outputs)
        if not inputs or not outputs or any(expr.dtype != DType.float32 for expr in outputs):
            raise ValueError("a differentiable Hotfish program needs inputs and float32 outputs")
        if transfer.cuda_shared and any(expr.is_parameter for expr in inputs):
            raise ValueError("CUDA-shared programs use tensor.input(name, ()) for scalar inputs")
        self.forward = _Invocation(device, inputs, outputs, transfer)
        self.targets = [index for index, expr in enumerate(inputs) if expr.dtype == DType.float32]
        self.backward = None
        if self.targets:
            cotangents = auxiliary_inputs(inputs, outputs, "@hotfish/cotangent/")
            gradients = vjp(outputs, [inputs[index] for index in self.targets], cotangents)
            self.backward = _Invocation(device, inputs + cotangents, gradients, transfer)

    def expand_gradients(self, gradients):
        result = [None] * len(self.forward.inputs)
        for index, gradient in zip(self.targets, gradients):
            result[index] = gradient
        return tuple(result)


def as_torch(device, inputs, outputs, *, cuda_shared=False):
    """Compile a Hotfish expression program as a first-order PyTorch callable."""
    import torch
    from torch.autograd.function import once_differentiable

    transfer = TorchTransfer(device, torch) if cuda_shared else HostTransfer()
    program = _DifferentiableProgram(device, inputs, outputs, transfer)

    class HotfishFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            result = program.forward(*torch_inputs(transfer, args))
            ctx.save_for_backward(*args)
            tensors = torch_outputs(transfer, result, args[0].device, torch)
            return tensors[0] if len(tensors) == 1 else tensors

        @staticmethod
        @once_differentiable
        def backward(ctx, *cotangents):
            args = ctx.saved_tensors
            gradients = program.backward(*torch_inputs(transfer, (*args, *cotangents)))
            return program.expand_gradients(torch_outputs(transfer, gradients, args[0].device, torch))

    return HotfishFunction.apply


def as_tensorflow(device, inputs, outputs, *, cuda_shared=False):
    """Compile a Hotfish expression program as a first-order TensorFlow callable."""
    import tensorflow as tf

    transfer = TensorFlowTransfer(device, tf) if cuda_shared else HostTransfer()
    program = _DifferentiableProgram(device, inputs, outputs, transfer)

    def invoke(execution, args):
        specs = execution.input_specs
        if len(args) != len(specs):
            raise ValueError(f"expected {len(specs)} Hotfish arguments, got {len(args)}")
        args = [tf.ensure_shape(arg, shape) for arg, (shape, _) in zip(args, specs)]
        return tensorflow_call(tf, transfer, execution, args, execution.output_specs)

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
