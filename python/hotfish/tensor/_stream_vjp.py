# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Reverse fixed schedules of tensor programs and user-supplied compute stages."""

from .._hotfish import tensor as t


class DifferentiableStage(t.Sequence):
    """A bound sequence with declared reads, writes and a reverse graph builder."""

    def __init__(self, inputs, outputs, vjp):
        super().__init__()
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        self.vjp = vjp
