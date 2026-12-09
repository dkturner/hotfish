# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from math import isqrt
from operator import index

from .. import DType
from .._hotfish.tensor import Expr, Sequence, Tensor, compile, vjp
from ._autodiff import auxiliary_inputs
from ._transfer import (HostTransfer, Storage, TensorFlowTransfer, TorchTransfer, device_lock,
                        tensorflow_call, torch_inputs, torch_outputs)


def _spec(expr):
    return tuple(expr.shape), expr.dtype


class _Dispatches:
    def __init__(self, device):
        self.device = device
        self.sequence = Sequence()
        self.pending = 0

    def append(self, program, inputs, outputs):
        self.sequence.append(program, inputs, outputs)
        self.pending += 1
        if self.pending == 128:
            self.flush()

    def flush(self):
        if self.pending:
            self.sequence.run(self.device)
            self.sequence = Sequence()
            self.pending = 0


class Rollout:
    """An open-loop tensor step repeated over a time-major action sequence."""

    def __init__(self, device, state, action, next_state, observations, parameters, checkpoint_interval, cuda_shared):
        state, next_state, observations, parameters = map(tuple, (state, next_state, observations, parameters))
        if not state or len(state) != len(next_state) or any(_spec(x) != _spec(y) for x, y in zip(state, next_state)):
            raise ValueError("rollout state declarations and next-state expressions must have matching shapes")
        inputs = (*state, action, *parameters)
        outputs = (*next_state, *observations)
        if any(expr.dtype != DType.float32 for expr in (*inputs, *outputs)):
            raise ValueError("rollout declarations and outputs must use float32")
        if any(isinstance(extent, str) for expr in (*inputs, *outputs) for extent in expr.shape):
            raise ValueError("rollout declarations and outputs need shapes known when they are compiled")
        if any(expr.is_parameter for expr in inputs):
            raise ValueError("rollouts use tensor.input(name, ()) for scalar parameters")
        if any(len(expr.shape) >= 8 for expr in (action, *observations)):
            raise ValueError("rollout actions and observations need room for a leading time axis")
        if checkpoint_interval is not None:
            checkpoint_interval = index(checkpoint_interval)
            if checkpoint_interval < 1:
                raise ValueError("checkpoint_interval must be positive")

        self._device = device
        self._state = tuple(map(_spec, state))
        self._action = _spec(action)
        self._observations = tuple(map(_spec, observations))
        self._parameters = tuple(map(_spec, parameters))
        self._cuda_shared = cuda_shared
        self._interval = checkpoint_interval
        self._lock = device_lock(device)
        seeds = auxiliary_inputs(inputs, outputs, "@hotfish/rollout/seed/")
        running = auxiliary_inputs((*inputs, *seeds), parameters, "@hotfish/rollout/accumulator/")
        derivatives = vjp(outputs, inputs, seeds)
        boundary = len(state) + 1
        cumulative = [g + previous for g, previous in zip(derivatives[boundary:], running)]
        zeros = vjp([Expr(0)], (*state, *seeds[len(state):], *parameters), [Expr(1)])
        with self._lock:
            self._forward = compile(device, inputs, outputs)
            self._reverse = compile(device, (*inputs, *seeds, *running), (*derivatives[:boundary], *cumulative))
            self._zeros = compile(device, (), zeros)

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

    def _work(self, specs):
        return tuple(Tensor(self._device, shape, dtype=dtype).view for shape, dtype in specs)

    def _upload(self, transfer, values, specs):
        storages = [self._storage(spec) for spec in specs]
        for storage, value in zip(storages, values):
            transfer.write(storage, value)
        return tuple(storage.view for storage in storages)

    def _run(self, transfer, args, *, checkpoints, export=True):
        ns = len(self._state)
        steps = int(args[ns].shape[0])
        if not steps:
            raise ValueError("rollout needs at least one timestep")
        # Saving every Kth state and recomputing K states at a time uses O(T/K + K) states.
        interval = min(steps, self._interval or (1 + isqrt(steps - 1)))
        with self._lock:
            actions = self._storage(self._action, steps)
            transfer.write(actions, args[ns])
            state = self._upload(transfer, args[:ns], self._state)
            parameters = self._upload(transfer, args[ns + 1:], self._parameters)
            final = [self._storage(spec) for spec in self._state] if export else []
            observations = [self._storage(spec, steps) for spec in self._observations] if export else []
            unused_observations = () if export else self._work(self._observations)
            scratch = [self._work(self._state) for _ in range(2)]
            saved = {0: state} if checkpoints else {}
            sequence = _Dispatches(self._device)
            for step in range(steps):
                if export and step + 1 == steps:
                    next_state = tuple(storage.view for storage in final)
                elif checkpoints and (step + 1) % interval == 0 and step + 1 < steps:
                    next_state = self._work(self._state)
                    saved[step + 1] = next_state
                else:
                    next_state = scratch[step % 2]
                views = tuple(storage.slot(step) for storage in observations) if export else unused_observations
                sequence.append(self._forward, (*state, actions.slot(step), *parameters), (*next_state, *views))
                state = next_state
            sequence.flush()
            result = tuple(transfer.read(storage) for storage in (*final, *observations))
            return result, (saved, actions, parameters, interval)

    def _backward(self, transfer, tape, seeds):
        saved, actions, parameters, interval = tape
        steps = actions.steps
        ns, no = len(self._state), len(self._observations)
        with self._lock:
            sequence = _Dispatches(self._device)
            zeros = self._work((*self._state, *self._observations, *self._parameters))
            sequence.append(self._zeros, (), zeros)
            current = []
            for seed, spec, zero in zip(seeds[:ns], self._state, zeros[:ns]):
                current.append(zero if seed is None else self._upload(transfer, [seed], [spec])[0])
            accumulators = zeros[ns + no:]
            observation_seeds = []
            for seed, spec in zip(seeds[ns:], self._observations):
                storage = None
                if seed is not None:
                    storage = self._storage(spec, steps)
                    transfer.write(storage, seed)
                observation_seeds.append(storage)
            final = [self._storage(spec) for spec in self._state]
            action_gradients = self._storage(self._action, steps)
            parameter_gradients = [self._storage(spec) for spec in self._parameters]
            states = [self._work(self._state) for _ in range(interval - 1)]
            unused_observations = self._work(self._observations)
            scratch = [self._work((*self._state, *self._parameters)) for _ in range(2)]
            for start in reversed(range(0, steps, interval)):
                end = min(start + interval, steps)
                block = [saved[start]]
                for step in range(start, end - 1):
                    next_state = states[step - start]
                    sequence.append(self._forward, (*block[-1], actions.slot(step), *parameters),
                                    (*next_state, *unused_observations))
                    block.append(next_state)
                for step in range(end - 1, start - 1, -1):
                    observation = [zero if storage is None else storage.slot(step)
                                   for storage, zero in zip(observation_seeds, zeros[ns:ns + no])]
                    args = (*block[step - start], actions.slot(step), *parameters,
                            *current, *observation, *accumulators)
                    if step == 0:
                        current = [storage.view for storage in final]
                        accumulators = [storage.view for storage in parameter_gradients]
                    else:
                        targets = scratch[step % 2]
                        current, accumulators = targets[:ns], targets[ns:]
                    sequence.append(self._reverse, args, (*current, action_gradients.slot(step), *accumulators))
            sequence.flush()
            return tuple(transfer.read(storage) for storage in (*final, action_gradients, *parameter_gradients))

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
