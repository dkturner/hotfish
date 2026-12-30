# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from .._hotfish.tensor import _Rollout
from ._transfer import (HostTransfer, Storage, TensorFlowTransfer, TorchTransfer, device_lock,
                        tensorflow_call, torch_inputs, torch_outputs)


def _spec(expr):
    return tuple(expr.shape), expr.dtype


class Rollout:
    """An open-loop tensor step repeated over a time-major action sequence."""

    def __init__(self, device, state, action, next_state, observations, parameters, checkpoint_interval, cuda_shared):
        state, next_state, observations, parameters = map(tuple, (state, next_state, observations, parameters))
        self._device = device
        self._state = tuple(map(_spec, state))
        self._action = _spec(action)
        self._observations = tuple(map(_spec, observations))
        self._parameters = tuple(map(_spec, parameters))
        self._cuda_shared = cuda_shared
        self._lock = device_lock(device)
        with self._lock:
            self._native = _Rollout(device, state, action, next_state, observations, parameters, checkpoint_interval)

    def _split(self, values):
        return tuple(values[:len(self._state)]), tuple(values[len(self._state):])

    def _arguments(self, state, actions, parameters):
        state, parameters = tuple(state), tuple(parameters)
        if len(state) != len(self._state) or len(parameters) != len(self._parameters):
            raise ValueError("rollout state or parameter count mismatch")
        if len(actions.shape) != len(self._action[0]) + 1 or tuple(actions.shape[1:]) != self._action[0]:
            raise ValueError(f"rollout actions need a leading time axis followed by {self._action[0]}")
        if actions.shape[0] == 0:
            raise ValueError("rollout needs at least one timestep")
        return (*state, actions, *parameters)

    def _storage(self, spec, steps=None):
        return Storage(self._device, *spec, self._cuda_shared, steps=steps)

    @staticmethod
    def _slots(storages, steps):
        return [[s.slot(i) if s else None for s in storages] for i in range(steps)] if storages else []

    def _upload(self, transfer, value, spec, steps=None):
        if value is None:
            return None
        storage = self._storage(spec, steps)
        transfer.write(storage, value)
        return storage

    def _run(self, transfer, args, *, checkpoints, export=True):
        ns = len(self._state)
        steps = int(args[ns].shape[0])
        with self._lock:
            actions = self._upload(transfer, args[ns], self._action, steps)
            state = [self._upload(transfer, v, spec).view for v, spec in zip(args, self._state)]
            params = [self._upload(transfer, v, spec).view for v, spec in zip(args[ns+1:], self._parameters)]
            final = [self._storage(spec) for spec in self._state] if export else []
            observations = [self._storage(spec, steps) for spec in self._observations] if export else []
            tape = self._native.forward(state, [actions.slot(i) for i in range(steps)], params,
                                        [s.view for s in final], self._slots(observations, steps), checkpoints)
            return tuple(transfer.read(s) for s in (*final, *observations)), (tape, actions)

    def _backward(self, transfer, tape, seeds):
        native, actions = tape
        steps = actions.steps
        with self._lock:
            final = [self._upload(transfer, v, spec) for v, spec in zip(seeds, self._state)]
            obs = [self._upload(transfer, v, spec, steps)
                   for v, spec in zip(seeds[len(final):], self._observations)]
            state = [self._storage(spec) for spec in self._state]
            da = self._storage(self._action, steps)
            params = [self._storage(spec) for spec in self._parameters]
            self._native.backward(native, [s.view if s else None for s in final], self._slots(obs, steps),
                                  [s.view for s in state], [da.slot(i) for i in range(steps)],
                                  [s.view for s in params])
            return tuple(transfer.read(s) for s in (*state, da, *params))

    def as_torch(self):
        """Return a PyTorch callable taking (initial_state, actions, parameters=())."""
        import torch
        from torch.autograd.function import once_differentiable

        owner = self
        transfer = TorchTransfer(self._device, torch) if self._cuda_shared else HostTransfer()

        class HotfishRollout(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args):
                ctx.device = args[0].device
                ctx.set_materialize_grads(False)
                values = torch_inputs(transfer, args)
                result, ctx.tape = owner._run(transfer, values, checkpoints=any(ctx.needs_input_grad))
                return torch_outputs(transfer, result, ctx.device, torch)

            @staticmethod
            @once_differentiable
            def backward(ctx, *seeds):
                if not transfer.cuda_shared:
                    seeds = tuple(None if seed is None else seed.detach().cpu().numpy() for seed in seeds)
                gradients = owner._backward(transfer, ctx.tape, seeds)
                return torch_outputs(transfer, gradients, ctx.device, torch)

        def run(initial_state, actions, parameters=()):
            return self._split(HotfishRollout.apply(*self._arguments(initial_state, actions, parameters)))

        return run

    def as_tensorflow(self):
        """Return a TensorFlow callable taking (initial_state, actions, parameters=())."""
        import tensorflow as tf

        transfer = TensorFlowTransfer(self._device, tf) if self._cuda_shared else HostTransfer()
        ns = len(self._state)
        nargs = ns + 1 + len(self._parameters)

        @tf.custom_gradient
        def execute(*args):
            horizon = args[ns].shape[0]
            out_specs = self._state + tuple(((horizon, *shape), dtype) for shape, dtype in self._observations)
            result = tensorflow_call(tf, transfer, lambda *x: self._run(transfer, x, checkpoints=False)[0],
                                     args, out_specs)

            def backward(*seeds):
                values = (*args, *(tf.zeros_like(out) if seed is None else seed for out, seed in zip(result, seeds)))

                def recompute(*data):
                    _, tape = self._run(transfer, data[:nargs], checkpoints=True, export=False)
                    return self._backward(transfer, tape, data[nargs:])

                specs = (*self._state, ((horizon, *self._action[0]), self._action[1]), *self._parameters)
                return tensorflow_call(tf, transfer, recompute, values, specs)

            return result, backward

        def run(initial_state, actions, parameters=()):
            return self._split(execute(*self._arguments(initial_state, actions, parameters)))

        return run


def compile_rollout(device, state, action, next_state, *, observations=(), parameters=(),
                    checkpoint_interval=None, cuda_shared=False):
    """Compile a batched functional step for checkpointed PyTorch or TensorFlow rollouts."""
    return Rollout(device, state, action, next_state, observations, parameters, checkpoint_interval, cuda_shared)
