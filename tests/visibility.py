# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Headless checks of GPU visibility, indirect records and stable compaction."""

from array import array
import math
from struct import pack, unpack
import unittest

from hotfish import direct, linalg

check = unittest.TestCase()
identity = linalg.Mat4f.identity()

# The culler must see these writes in this frame. Pad both the header and each record.
GENERATE = """#version 450
layout(local_size_x=128) in;
layout(std430, binding=0) writeonly buffer InputData { uint data[]; };
layout(push_constant) uniform Options { uint count; uint limit; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count) return;
    uint base = 1 + i * 7;
    data[base] = i ^ 0xdeadbeefu;
    data[base+1] = floatBitsToUint(i % 7 < pc.limit ? 0.0 : 2.0);
    data[base+2] = 0;
    data[base+3] = floatBitsToUint(0.5);
    data[base+4] = floatBitsToUint(0.25);
    data[base+5] = i;
    data[base+6] = ~i;
}
"""


def multilevel(device):
    capacity = 32777  # Three scan levels and a partially filled final workgroup.
    group = device.add_resource_group()
    culler = direct.InstanceCuller(group, capacity, 28, host_visible=True)
    stream = group.allocate_buffer(4 + 28*capacity)
    generate = group.add_compute_pipeline(direct.Shader.compile(GENERATE, direct.ShaderType.COMPUTE), 1, 8)
    write = direct.ComputeBinding(stream, direct.ComputeAccess.WRITE)

    def record(frame, count, limit):
        frame.dispatch(generate, [write], push_constants=pack("=2I", count, limit),
                       groups=(max(1, (count+127)//128), 1, 1))
        culler.record_indexed(frame, identity, stream, stream, count, 36, first_index=3, vertex_offset=-2,
                              bounds_offset=8, bounds_stride=28, instance_offset=4)

    for n, limit in [(capacity, 7), (capacity, 0), (capacity, 3), (16384, 2),
                     (129, 5), (128, 1), (127, 2), (1, 1), (0, 7)]:
        with direct.DrawScope(device) as frame:
            record(frame, n, limit)
            frame.submit().wait()
        selected = [i for i in range(n) if i % 7 < limit]
        command = unpack("=IIIiI", culler.arguments.get_data())
        assert command == (36, len(selected), 3, -2, 0), (n, limit, command)
        if selected:
            ids = array("I", culler.source_indices.get_data(0, 4*len(selected)))
            assert list(ids) == selected
            data = array("I", culler.instances.get_data(0, 28*len(selected)))
            assert list(data[::7]) == [i ^ 0xdeadbeef for i in selected]
            assert list(data[5::7]) == selected
            assert list(data[6::7]) == [i ^ 0xffffffff for i in selected]

    # Reuse all resources, including scratch storage, with work still queued.
    for i in range(device.frame_slot_count() + 1):
        with direct.DrawScope(device) as frame:
            record(frame, 1000, 7)
            record(frame, 1000, 1)
            done = frame.submit()
    done.wait()
    assert unpack("=I", culler.arguments.get_data(4, 4)) == (143,)


def planes(device):
    group = device.add_resource_group()
    culler = direct.InstanceCuller(group, 32, 4, host_visible=True)
    bounds = group.allocate_buffer(32*16)
    instances = group.allocate_buffer(32*4)
    instances.set_data(0, pack("=32I", *range(32)))

    def compare(matrix, spheres, expected):
        bounds.set_data(0, b"".join(pack("=4f", *sphere) for sphere in spheres))
        with direct.DrawScope(device) as frame:
            culler.record(frame, matrix, bounds, instances, len(spheres), 6, first_vertex=2)
            frame.submit().wait()
        assert unpack("=4I", culler.arguments.get_data(0, 16)) == (6, len(expected), 2, 0)
        assert list(array("I", culler.instances.get_data(0, len(expected)*4))) == expected

    # One outside and one tangent sphere for each of the six Vulkan clip planes.
    spheres = []
    for axis, low, high in [(0, -1, 1), (1, -1, 1), (2, 0, 1)]:
        for center in [low-.5, low-.25, high+.5, high+.25]:
            sphere = [0, 0, .5, .25]
            sphere[axis] = center
            spheres.append(sphere)
    spheres.extend([(0, 0, 0, 0), (0, 0, 1, 0), (math.nan, 0, 0, 1), (0, 0, 0, -1), (0, 0, 0, math.inf)])
    compare(identity, spheres, [1, 3, 5, 7, 9, 11, 12, 13])

    # Perspective clip w=z, near=1 and far=2. The sloping side plane is x=z.
    vec = linalg.Vec4f
    projection = linalg.Mat4f(vec(1, 0, 0, 0), vec(0, 1, 0, 0), vec(0, 0, 2, 1), vec(0, 0, -2, 0))
    compare(projection, [(1.63, 0, 1.5, .1), (1.66, 0, 1.5, .1), (0, 0, -1, .1),
                         (0, 0, .9, .125), (0, 0, 2.25, .25), (0, 0, 3, .25)], [0, 3, 4])
    projection[2].z = 1
    projection[3].z = -1
    compare(projection, [(0, 0, 10000, 1), (0, 0, .25, .1)], [0])

    for args in [(0, 4), (1, 0), (1, 7), (2**32-1, 16)]:
        with check.assertRaises(ValueError):
            direct.InstanceCuller(group, *args)
    bad = linalg.Mat4f.identity()
    bad[1].x = math.inf
    with direct.DrawScope(device) as frame:
        for options in [dict(instance_count=33), dict(bounds_stride=12), dict(bounds_offset=1),
                        dict(instance_offset=4), dict(bounds_offset=16), dict(clip_from_world=bad),
                        dict(instances=culler.instances), dict(bounds=culler.source_indices)]:
            args = dict(clip_from_world=identity, bounds=bounds, instances=instances, instance_count=32, vertex_count=3)
            with check.assertRaises(ValueError):
                culler.record(frame, **(args | options))
        frame.submit().wait()


if __name__ == "__main__":
    try:
        device = direct.Device(graphics=True, validation=True)
    except RuntimeError as error:
        if str(error) == "no Vulkan graphics and compute device found":
            raise SystemExit(77)
        raise
    multilevel(device)
    planes(device)
    print(device.adapter.name, "GPU visibility checks passed")
