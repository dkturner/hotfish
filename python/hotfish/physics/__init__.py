# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Coupled rigid and deformable simulation."""

from .._hotfish.physics import *
from ._blocks import (Coulomb, NormalBarrier, VertexBlock, bound_displacement, floor_contact,
                      inertia_block, local_block, spring_block)
from ._surface import DAT, ContactPairs, Features, Surface, SurfaceIndex, spring_sweep
from ._particles import Particles, ParticleIndex, ParticlePairs, ParticleQuery, ParticleRigidQuery, ParticleCoupling, particle_step
from ._rods import Rods
from ._obstacles import DistanceField, SDFCollection, SurfaceProjection
from ._camera import PoseCamera, RobotCamera
from ._mesh import BodyMesh
from ._solid import TetrahedralMesh
from ._urdf import URDFRobot, import_urdf, load_urdf


def initial_values(model, batch_size=1):
    """Create independent float32 NumPy arrays for a functional rollout, in entity-major order."""
    from operator import index
    import numpy as np

    batch_size = index(batch_size)
    if batch_size < 1:
        raise ValueError("state batch size must be positive")

    def repeated(rows):
        return np.repeat(np.asarray(rows, dtype=np.float32)[:, None, :], batch_size, axis=1)

    poses = model.rigid_rest_poses
    vertices = model.deformable_rest_positions
    if poses:
        origins = repeated([pose.position for pose in poses])
        rigid = RigidState(origins, repeated([pose.orientation for pose in poses]),
                           np.zeros_like(origins), np.zeros_like(origins))
    if vertices:
        positions = repeated(vertices)
        soft = DeformableState(positions, np.zeros_like(positions))
        return CoupledState(*rigid, *soft) if poses else soft
    if poses:
        return rigid
    raise ValueError("state requires a nonempty model")
