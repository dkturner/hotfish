# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from .. import geom
from .._hotfish.physics import RigidBody


@dataclass(frozen=True)
class BodyMesh:
    """Triangle mesh in a body's local frame, with a name used for segmentation."""

    body: RigidBody | int
    mesh: geom.TriangleMesh
    label: str
