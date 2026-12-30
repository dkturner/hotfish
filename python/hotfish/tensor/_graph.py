# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Ordered updates of persistent tensors."""

from contextlib import contextmanager
from contextvars import ContextVar
from operator import index

from .._hotfish import tensor as t
from ._stream_vjp import DifferentiableStage

# Keep Python-owned buffers referenced by custom adjoints alive with the sequence.
_owners = ContextVar("vjp_owners")


def _view(x):
    return x.view if isinstance(x, t.Tensor) else x


def _views(values):
    return tuple(map(_view, values))


class State:
    """A live read of storage. Use snapshot() to preserve the value across writes."""

    def __init__(self, graph, storage):
        self.graph = graph
        self.storage = storage
        self.value = graph.input(storage)

    def snapshot(self):
        return self.graph.snapshot(self.value)

    def update(self, value):
        self.graph.output(value, self.storage)


class StreamGraph(t.StreamGraph):
    """A stream graph with persistent state, ordered stages and fixed-trip loops."""

    def __init__(self, device):
        super().__init__(device)
        self.device = device

    def stage(self, body, repetitions=1, *, inputs=(), outputs=(), vjp=None, replay=True):
        """Append a bound sequence. For reverse mode declare every read and write.

        vjp(graph, inputs, outputs, seeds) receives pre-step input views,
        post-step output views and cotangent views. Return one expression
        per input, using None for discrete inputs. List in-place state in both
        inputs and outputs. The callback builds a graph once at compile time.
        Set replay=False to retain nondeterministic outputs across checkpoints.
        """
        repetitions = index(repetitions)
        if vjp is None and hasattr(body, "_append_to"):
            return body._append_to(self, repetitions)
        if isinstance(body, DifferentiableStage) and vjp is None:
            inputs, outputs, vjp = body.inputs, body.outputs, body.vjp
        if vjp is None:
            return super().stage(body, repetitions)
        sources, targets = _views(inputs), _views(outputs)

        def reverse(graph, before, after, seeds):
            _owners.get().append(graph)
            # Preserve identity for aliases in user callbacks.
            return tuple(vjp(graph, sources, tuple(after), tuple(seeds)))

        self._stage(body, repetitions, sources, targets, reverse, replay)

    def compile_vjp(self, outputs, wrt, cotangents, gradients, *, checkpoint_interval=None):
        """Compile one forward evaluation and reverse pass into a reusable Sequence.

        Cotangents seed the final outputs. Gradients receive derivatives with
        respect to initial values of wrt. Supply separate float32 buffers.
        Checkpointing replays deterministic blocks of the given operation count.
        """
        args = tuple(map(_views, (outputs, wrt, cotangents, gradients)))
        retained = [args]
        token = _owners.set(retained)
        try:
            return self._compile_vjp(*args, checkpoint_interval, retained)
        finally:
            _owners.reset(token)

    def state(self, storage):
        return State(self, storage)

    @contextmanager
    def repeat(self, count):
        """Build the body once. Declare its inputs and state on the yielded graph."""
        body = StreamGraph(self.device)
        yield body
        self._repeat(body, index(count))

    @contextmanager
    def fixed_point(self, state, parameters, *, iterations, adjoint_iterations=None):
        """Iterate a contractive map and implicitly differentiate its equilibrium.

        The body must overwrite only state and declare every other float input
        in parameters. Use repeat instead for the exact finite-step derivative.
        """
        state, parameters = tuple(state), tuple(parameters)
        count = index(iterations)
        reverse = count if adjoint_iterations is None else index(adjoint_iterations)
        if not state or min(count, reverse) < 1:
            raise ValueError("fixed_point needs state and positive iteration counts")
        body = StreamGraph(self.device)
        yield body
        self._fixed_point(body, _views(state), _views(parameters), count, reverse)

    def colored(self, state, coloring, update):
        """Apply update(live_values, row_ids) to one group at a time.

        The callback returns replacement rows in group order. Within a color
        every row reads the same version, including all preceding colors.
        """
        if state.graph is not self or coloring.size != state.value.shape[0]:
            raise ValueError("coloring must address this graph's state")
        self._colored(_view(state.storage), coloring, update)
