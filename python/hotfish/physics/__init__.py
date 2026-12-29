# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Coupled rigid and deformable simulation."""

from .._hotfish.physics import *
from ._blocks import (
    Coulomb as Coulomb,
    NormalBarrier as NormalBarrier,
    VertexBlock as VertexBlock,
    bound_displacement as bound_displacement,
    floor_contact as floor_contact,
    inertia_block as inertia_block,
    local_block as local_block,
    spring_block as spring_block,
)
from ._surface import (
    DAT as DAT,
    ContactPairs as ContactPairs,
    Features as Features,
    Surface as Surface,
    SurfaceIndex as SurfaceIndex,
    spring_sweep as spring_sweep,
)
from ._particles import (
    Particles as Particles,
    ParticleIndex as ParticleIndex,
    ParticlePairs as ParticlePairs,
    ParticleQuery as ParticleQuery,
    ParticleRigidQuery as ParticleRigidQuery,
    ParticleCoupling as ParticleCoupling,
    particle_step as particle_step,
)
from ._rods import Rods as Rods
from ._obstacles import (
    DistanceField as DistanceField,
    SDFCollection as SDFCollection,
    SurfaceProjection as SurfaceProjection,
)
from ._camera import PoseCamera as PoseCamera, RobotCamera as RobotCamera
from ._mesh import BodyMesh as BodyMesh
from ._solid import TetrahedralMesh as TetrahedralMesh
from ._urdf import URDFRobot as URDFRobot, import_urdf as import_urdf, load_urdf as load_urdf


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
