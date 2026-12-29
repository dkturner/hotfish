# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Compile symbolic tensor expressions into reusable Vulkan compute programs."""

from .._hotfish.tensor import *
from ._autodiff import as_tensorflow as as_tensorflow, as_torch as as_torch
from ._memory import cuda_memory_pool as cuda_memory_pool, from_torch as from_torch
from ._rollout import Rollout as Rollout, compile_rollout as compile_rollout
from ._graph import (
    Coloring as Coloring,
    State as State,
    StreamGraph as StreamGraph,
    solve_symmetric_3x3 as solve_symmetric_3x3,
)
from ._stream_vjp import DifferentiableStage as DifferentiableStage
