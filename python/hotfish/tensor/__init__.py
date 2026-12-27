# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Compile symbolic tensor expressions into reusable Vulkan compute programs."""

from .._hotfish.tensor import *
from ._autodiff import as_tensorflow, as_torch
from ._memory import cuda_memory_pool, from_torch
from ._rollout import Rollout, compile_rollout
from ._graph import Coloring, State, StreamGraph, solve_symmetric_3x3
from ._stream_vjp import DifferentiableStage
