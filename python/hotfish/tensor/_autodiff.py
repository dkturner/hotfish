# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from .. import DType
from .._hotfish.tensor import compile, input, vjp
from ._transfer import (HostTransfer, Storage, TensorFlowTransfer, TorchTransfer, check_layout, concrete_shape,
                        device_lock, is_dynamic, resolve_extents, static_shape, tensorflow_call, torch_inputs,
                        torch_outputs)

_differentiable = (DType.float16, DType.bfloat16, DType.float32)


def auxiliary_inputs(inputs, outputs, prefix):
    names = {expr.name for expr in inputs}
    while any(name.startswith(prefix) for name in names):
        prefix = "@" + prefix
    return tuple(input(f"{prefix}{i}", expr.shape, expr.dtype) for i, expr in enumerate(outputs))


class _Invocation:
    def __init__(self, device, inputs, outputs, transfer):
        self.device = device
        self.transfer = transfer
        self.lock = device_lock(device)
        self.input_specs = [(tuple(expr.shape), expr.dtype) for expr in inputs]
        self.output_specs = [(tuple(expr.shape), expr.dtype) for expr in outputs]
        self.parameters = [expr.is_parameter for expr in inputs]
        self.dynamic = any(is_dynamic(shape) for shape, _ in (*self.input_specs, *self.output_specs))
        self.extents = None
        with self.lock:
            self.program = compile(device, inputs, outputs)
            if not self.dynamic:
                self.allocate({})

    def allocate(self, extents):
        # Storage for run-time extents is replaced whenever the extents change; results are always copied out.
        def storage(shape, dtype):
            return Storage(self.device, concrete_shape(shape, extents), dtype, self.transfer.cuda_shared)

        self.inputs = [None if parameter else storage(*spec) for parameter, spec in zip(self.parameters, self.input_specs)]
        self.outputs = [storage(*spec) for spec in self.output_specs]
        self.output_views = [storage.view for storage in self.outputs]
        self.extents = extents

    def __call__(self, *arrays):
        if len(arrays) != len(self.input_specs):
            raise ValueError(f"expected {len(self.input_specs)} Hotfish arguments, got {len(arrays)}")
        with self.lock:
            if self.dynamic:
                extents = resolve_extents(self.input_specs, arrays)
                if extents != self.extents:
                    self.allocate(extents)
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
        if not inputs or not outputs:
            raise ValueError("a Hotfish framework callable needs inputs and outputs")
        if transfer.cuda_shared and any(expr.is_parameter for expr in inputs):
            raise ValueError("CUDA-shared programs use tensor.input(name, ()) for scalar inputs")
        self.forward = _Invocation(device, inputs, outputs, transfer)
        self.targets = [index for index, expr in enumerate(inputs) if expr.dtype in _differentiable]
        self.differentiated_outputs = [index for index, expr in enumerate(outputs) if expr.dtype in _differentiable]
        self.backward = None
        if self.targets and self.differentiated_outputs:
            floating_outputs = [outputs[index] for index in self.differentiated_outputs]
            cotangents = auxiliary_inputs(inputs, floating_outputs, "@hotfish/cotangent/")
            gradients = vjp(floating_outputs, [inputs[index] for index in self.targets], cotangents)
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
            forward = program.forward
            result = forward(*torch_inputs(transfer, args, forward.input_specs))
            ctx.save_for_backward(*args)
            tensors = torch_outputs(transfer, result, args[0].device, torch, forward.output_specs)
            ctx.mark_non_differentiable(*(value for value, (_, dtype) in zip(tensors, forward.output_specs)
                                          if dtype not in _differentiable))
            return tensors[0] if len(tensors) == 1 else tensors

        @staticmethod
        @once_differentiable
        def backward(ctx, *cotangents):
            args = ctx.saved_tensors
            backward = program.backward
            if backward is None:
                return (None,) * len(args)
            seeds = tuple(cotangents[i] for i in program.differentiated_outputs)
            gradients = backward(*torch_inputs(transfer, (*args, *seeds), backward.input_specs))
            return program.expand_gradients(torch_outputs(transfer, gradients, args[0].device,
                                                          torch, backward.output_specs))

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
        args = [tf.ensure_shape(arg, static_shape(shape)) for arg, (shape, _) in zip(args, specs)]
        for arg, (_, dtype) in zip(args, specs):
            expected = tf.as_dtype(dtype.name)
            if arg.dtype != expected:
                raise ValueError(f"expected Hotfish tensor with dtype {expected.name}")
        return tensorflow_call(tf, transfer, execution, args, execution.output_specs)

    @tf.custom_gradient
    def hotfish_function(*args):
        result = invoke(program.forward, args)

        def backward(*cotangents):
            if program.backward is None:
                return (None,) * len(args)
            seeds = tuple(tf.zeros_like(result[i]) if cotangents[i] is None else cotangents[i]
                          for i in program.differentiated_outputs)
            gradients = invoke(program.backward, (*args, *seeds))
            return program.expand_gradients(gradients)

        return (result[0] if len(result) == 1 else result), backward

    return hotfish_function
