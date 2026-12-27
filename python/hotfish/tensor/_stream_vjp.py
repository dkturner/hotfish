# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Reverse fixed schedules of tensor programs and user-supplied compute stages."""

from dataclasses import dataclass
from operator import index

from .. import DType
from .._hotfish import tensor as t
from ._autodiff import auxiliary_inputs


class DifferentiableStage(t.Sequence):
    """A bound sequence with declared reads, writes and a reverse graph builder."""

    def __init__(self, inputs, outputs, vjp):
        super().__init__()
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        self.vjp = vjp


def _view(x):
    return x.view if isinstance(x, t.Tensor) else x


class _Views:
    """Canonicalize repeated bindings, rejecting ambiguous storage versions."""

    def __init__(self):
        self.buffers = {}

    def bind(self, value):
        v = _view(value)
        if not isinstance(v, t.TensorView):
            raise TypeError("expected a Tensor or TensorView")
        stride = 1
        for n, step in zip(reversed(v.shape), reversed(v.strides)):
            if n > 1 and step != stride:
                raise ValueError("stream VJP requires packed views")
            stride *= n
        views = self.buffers.setdefault(v.buffer, [])
        for other in views:
            if v.offset == other.offset and v.shape == other.shape and v.dtype == other.dtype:
                return other
            if v.offset < other.offset + other.byte_size and other.offset < v.offset + v.byte_size:
                raise ValueError("stream VJP cannot differentiate partially overlapping views")
        views.append(v)
        return v


@dataclass(eq=False)
class _Step:
    forward: t.Sequence
    inputs: tuple
    outputs: tuple
    rule: object
    replay: bool = True
    declarations: tuple = ()
    expressions: tuple = ()


def _steps(graph, views):
    rules = iter(graph._rules)
    for seq, count, declarations, expressions, inputs, outputs in graph._linearize():
        if expressions:
            yield _Step(seq, tuple(map(views.bind, inputs)), tuple(map(views.bind, outputs)),
                        None, True, declarations, expressions)
            continue
        body, inputs, outputs, rule, replay = next(rules)
        if body is not None:
            yield from list(_steps(body, views)) * count
            continue
        if rule is None:
            raise ValueError("bound stage has no VJP. Declare inputs, outputs and a vjp callback")
        inputs, outputs = tuple(map(views.bind, inputs)), tuple(map(views.bind, outputs))
        if not outputs or len(set(outputs)) != len(outputs):
            raise ValueError("a custom VJP needs distinct output views")
        yield from [_Step(seq, inputs, outputs, rule, replay)] * count


def _float(v):
    return v.dtype == DType.float32


class _Compiler:
    def __init__(self, device):
        self.device = device
        self.graph = t.StreamGraph(device)
        self.copies = {}
        self.adjoints = {}
        self.reverse = {}

    def storage(self, v):
        return t.Tensor(self.device, v.shape, dtype=v.dtype).view

    def copy(self, source, target):
        spec = tuple(source.shape), source.dtype
        if spec not in self.copies:
            x = t.input("copy", *spec)
            self.copies[spec] = t.compile(self.device, [x], [x])
        seq = t.Sequence()
        seq.append(self.copies[spec], [source], [target])
        self.graph.stage(seq)

    def derivative(self, step):
        # Reuse the same bound programs on every visit to a loop body.
        if step in self.reverse:
            return self.reverse[step]
        graph = t.StreamGraph(self.device)
        seeds = [self.adjoints.get(v) for v in step.outputs]
        # During reverse execution the live views contain pre-step values.
        # Only custom rules may also need the values after an overwrite.
        saved = {}
        if step.rule is not None:
            saved = {v: self.storage(v) for v in step.outputs if v in step.inputs}
            after = tuple(saved.get(v, v) for v in step.outputs)
            terms = tuple(step.rule(graph, step.inputs, after, tuple(seeds)))
            if len(terms) != len(step.inputs):
                raise ValueError("stage VJP must return one gradient per input")
        else:
            targets = [x for x in step.declarations if _float(x)]
            terms = [None] * len(step.inputs)
            if targets and seeds[0] is not None:
                cot = auxiliary_inputs(step.declarations, step.expressions, "@seed")
                gradients = t.vjp(step.expressions, targets, cot)
                program = t.compile(self.device, [*step.declarations, *cot], gradients)
                local = [self.storage(x) for x in targets]
                seq = t.Sequence()
                seq.append(program, [*step.inputs, *seeds], local)
                graph.stage(seq)
                values = iter(local)
                terms = [graph.input(next(values)) if _float(v) else None for v in step.inputs]

        # A callback may reference any seed. Evaluate all contributions before
        # replacing even one adjoint. Multiple reads of a view add together.
        contributions = {}
        for v, term in zip(step.inputs, terms):
            if not _float(v):
                if term is not None:
                    raise ValueError("discrete stage inputs need None gradients")
                continue
            if term is None and step.rule is None:
                continue  # An expression with a discrete result cuts the gradient.
            if not isinstance(term, t.Expr) or tuple(term.shape) != tuple(v.shape) or not _float(term):
                raise ValueError("stage VJP must return a float32 expression matching each float input")
            contributions[v] = term if v not in contributions else contributions[v] + term
        if step.rule is not None:
            contributions = {v: graph.snapshot(term) for v, term in contributions.items()}
        for v in dict.fromkeys((*contributions, *step.outputs)):
            if not _float(v):
                continue
            dest = self.adjoints[v]
            if v not in contributions:
                value = t.full(v.shape, 0)
            elif v in step.outputs:
                value = contributions[v]
            else:
                value = graph.input(dest) + contributions[v]
            graph.output(value, dest)
        result = saved, graph.compile()
        self.reverse[step] = result
        return result

    def run(self, steps, outputs, wrt, seeds, gradients, interval):
        graph = self.graph
        written = dict.fromkeys(v for step in steps for v in step.outputs)
        for step in steps:
            for v in (*step.inputs, *step.outputs):
                if v.dtype in (DType.float16, DType.bfloat16):
                    raise ValueError("stream VJP currently supports float32 and discrete inputs")
                if _float(v) and v not in self.adjoints:
                    self.adjoints[v] = self.storage(v)
        for v in (*outputs, *wrt):
            if v not in self.adjoints:
                self.adjoints[v] = self.storage(v)

        # Checkpoints save only live-ins that can be overwritten. Within a
        # block, reuse the tape for the same views across all replays.
        tape = {}

        def record(block, retained=None):
            seen, history = set(), []
            for step in block:
                seen.update(step.inputs)
                old = {}
                for v in step.outputs:
                    if v in seen:
                        key = len(history), v
                        if key not in tape:
                            tape[key] = self.storage(v)
                        old[v] = tape[key]
                        self.copy(v, old[v])
                seen.update(step.outputs)
                if retained and len(history) in retained:
                    for v, temp in retained[len(history)].items():
                        self.copy(temp, v)
                else:
                    graph.stage(step.forward)
                history.append((step, old))
            return history

        checkpoints = []
        if interval is None:
            history = record(steps)
        else:
            for start in range(0, len(steps), interval):
                block = steps[start:start+interval]
                initial, defined, retained = {}, set(), {}
                for i, step in enumerate(block):
                    for v in step.inputs:
                        if v in written and v not in defined and v not in initial:
                            initial[v] = self.storage(v)
                            self.copy(v, initial[v])
                    defined.update(step.outputs)
                    graph.stage(step.forward)
                    if not step.replay:
                        # Preserve the exact order of nondeterministic results,
                        # e.g. parallel enumeration of active contact pairs.
                        retained[i] = {v: self.storage(v) for v in step.outputs}
                        for v, temp in retained[i].items():
                            self.copy(v, temp)
                checkpoints.append((block, initial, retained))

        final = {v: self.storage(v) for v in written}
        for v, saved in final.items():
            self.copy(v, saved)
        for v, adjoint in self.adjoints.items():
            graph.output(t.full(v.shape, 0), adjoint)
        for v, seed in zip(outputs, seeds):
            adjoint = self.adjoints[v]
            graph.output(graph.input(adjoint) + graph.input(seed), adjoint)

        def reverse(history):
            for step, old in reversed(history):
                saved, backward = self.derivative(step)
                for v, temp in saved.items():
                    self.copy(v, temp)
                for v, temp in old.items():
                    if v in step.inputs:
                        self.copy(temp, v)
                graph.stage(backward)
                for v, temp in old.items():
                    if v not in step.inputs:
                        self.copy(temp, v)

        if interval is None:
            reverse(history)
        else:
            for block, initial, retained in reversed(checkpoints):
                for v, temp in initial.items():
                    self.copy(temp, v)
                reverse(record(block, retained))

        for v, saved in final.items():
            self.copy(saved, v)
        for v, target in zip(wrt, gradients):
            self.copy(self.adjoints[v], target)
        return graph.compile()


def compile_vjp(graph, outputs, wrt, cotangents, gradients, checkpoint_interval):
    views = _Views()
    steps = list(_steps(graph, views))
    outputs, wrt, seeds, gradients = (
        tuple(map(views.bind, values)) for values in (outputs, wrt, cotangents, gradients)
    )
    if not outputs or not wrt or len(outputs) != len(seeds) or len(wrt) != len(gradients):
        raise ValueError("supply one cotangent per output and one gradient destination per input")
    for v, other in zip((*outputs, *wrt), (*seeds, *gradients)):
        if not _float(v) or not _float(other) or v.shape != other.shape:
            raise ValueError("stream VJP bindings must be matching float32 views")
    used = {v for step in steps for v in (*step.inputs, *step.outputs)}
    used.update((*outputs, *wrt, *seeds))
    if len(set(gradients)) != len(gradients) or set(gradients) & used:
        raise ValueError("gradient destinations must be distinct from other bindings")
    if set(seeds) & {v for step in steps for v in step.outputs}:
        raise ValueError("cotangents must not be overwritten by the graph")
    if checkpoint_interval is not None:
        checkpoint_interval = index(checkpoint_interval)
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")
    return _Compiler(graph.device).run(steps, outputs, wrt, seeds, gradients, checkpoint_interval)


def fixed_point_rule(body, state, iterations):
    """Differentiate x = F(x, p) using the adjoint fixed-point iteration."""
    def backward(graph, before, after, seeds):
        views = _Views()
        steps = list(_steps(body, views))
        variables = tuple(map(views.bind, before))
        n = len(state)
        if not all(map(_float, variables)) or len(set(variables)) != len(variables):
            raise ValueError("fixed-point state and parameters must be distinct float32 tensors")
        reads = {v for step in steps for v in step.inputs if _float(v)}
        writes = {v for step in steps for v in step.outputs}
        if writes != set(variables[:n]) or not reads.issubset(variables):
            raise ValueError("declare all fixed-point parameters and write only the declared state")

        def allocate(view):
            return t.Tensor(body.device, view.shape)

        # Keep both the initial guess and the final iterate immutable outside
        # this local solve. Each VJP linearizes one iteration at the same x*.
        original = [graph.snapshot(graph.input(v)) for v in before[:n]]
        adjoint = list(map(allocate, seeds))
        derivatives = list(map(allocate, before))
        for seed, dest in zip(seeds, adjoint):
            graph.output(graph.input(seed), dest)
        reverse = body.compile_vjp(state, before, adjoint, derivatives)
        loop = t.StreamGraph(body.device)
        for x, solution in zip(state, after):
            loop.output(loop.input(solution), x)
        loop.stage(reverse)
        for dest, seed, dx in zip(adjoint, seeds, derivatives):
            loop.output(loop.input(seed) + loop.input(dx), dest)
        graph.stage(loop.compile(), iterations)
        for x, value in zip(state, original):
            graph.output(value, x)
        # A locally unique equilibrium is independent of its initial guess.
        return [t.full(v.shape, 0) for v in before[:n]] + [graph.input(d) for d in derivatives[n:]]

    return backward
