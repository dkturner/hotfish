# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Hotfish rendering, canvas and tensor bindings."""

import sys as _sys

if _sys.platform == "darwin":
    import os as _os
    from pathlib import Path as _Path

    _icd = _Path(__file__).resolve().parent / "_vulkan" / "MoltenVK_icd.json"
    if _icd.is_file():
        _drivers = _os.environ.get("VK_ADD_DRIVER_FILES", "").split(_os.pathsep)
        if str(_icd) not in _drivers:
            _os.environ["VK_ADD_DRIVER_FILES"] = _os.pathsep.join(filter(None, [*_drivers, str(_icd)]))

from ._hotfish import (
    DType as DType,
    float8 as float8,
    float16 as float16,
    bfloat16 as bfloat16,
    float32 as float32,
    float64 as float64,
    int8 as int8,
    int16 as int16,
    int32 as int32,
    int64 as int64,
    uint8 as uint8,
    uint16 as uint16,
    uint32 as uint32,
    uint64 as uint64,
)
from . import canvas, direct, geom, linalg, physics, pyscene, tensor
